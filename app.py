"""LegalGPT FastAPI service: secure browser sessions, bounded work and SSE streaming."""
from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import json
import mimetypes
import os
import secrets
import sqlite3
import subprocess
import tempfile
import uuid
from concurrent.futures import ProcessPoolExecutor
from contextlib import asynccontextmanager, contextmanager
from io import BytesIO
from pathlib import Path

from fastapi import FastAPI, HTTPException, UploadFile, File, Form, Request
from fastapi.responses import FileResponse, StreamingResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool
from dotenv import load_dotenv

BASE = Path(__file__).resolve().parent
load_dotenv(BASE / ".env")
DB_PATH = Path(os.getenv("LEGALGPT_DB_PATH", str(BASE / "legalgpt.sqlite3")))
UPLOAD_DIR = BASE / "uploads"
MAX_FILE_BYTES = int(os.getenv("MAX_FILE_BYTES", str(15 * 1024 * 1024)))
MAX_TOTAL_UPLOAD_BYTES = int(os.getenv("MAX_TOTAL_UPLOAD_BYTES", str(30 * 1024 * 1024)))
MAX_FILES = int(os.getenv("MAX_FILES", "5"))
MAX_TOTAL_TEXT = int(os.getenv("MAX_ATTACHMENT_TEXT", "30000"))
MAX_QUESTION_CHARS = int(os.getenv("MAX_QUESTION_CHARS", "4000"))
MAX_CONCURRENT_GENERATIONS = max(1, int(os.getenv("MAX_CONCURRENT_GENERATIONS", "2")))
OCR_PROCESS_WORKERS = max(0, int(os.getenv("OCR_PROCESS_WORKERS", "1")))
COOKIE_NAME = "legalgpt_sid"
COOKIE_SECURE = os.getenv("COOKIE_SECURE", "false").lower() == "true"
SESSION_SECRET = os.getenv("LEGALGPT_SESSION_SECRET", "").encode("utf-8") or secrets.token_bytes(32)
ALLOWED = {".png": "image", ".jpg": "image", ".jpeg": "image", ".webp": "image",
           ".pdf": "pdf", ".docx": "docx", ".doc": "doc"}

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
_runtime = None
_chatbot_module = None
_search_function = None
_ocr_pool: ProcessPoolExecutor | None = None
_generation_semaphore: asyncio.Semaphore | None = None
_chat_locks: dict[str, asyncio.Lock] = {}
_chat_locks_guard = asyncio.Lock()


def _sign_session(session_id: str) -> str:
    signature = hmac.new(SESSION_SECRET, session_id.encode("ascii"), hashlib.sha256).hexdigest()
    return f"{session_id}.{signature}"


def _valid_session(cookie: str | None) -> str | None:
    if not cookie or "." not in cookie:
        return None
    session_id, signature = cookie.split(".", 1)
    if len(session_id) != 64 or any(ch not in "0123456789abcdef" for ch in session_id):
        return None
    expected = hmac.new(SESSION_SECRET, session_id.encode("ascii"), hashlib.sha256).hexdigest()
    return session_id if hmac.compare_digest(signature, expected) else None


@asynccontextmanager
async def lifespan(application):
    global _runtime, _chatbot_module, _ocr_pool, _generation_semaphore
    init_db()
    _generation_semaphore = asyncio.Semaphore(MAX_CONCURRENT_GENERATIONS)
    if OCR_PROCESS_WORKERS:
        _ocr_pool = ProcessPoolExecutor(max_workers=OCR_PROCESS_WORKERS)
    try:
        import importlib
        _chatbot_module = await asyncio.to_thread(importlib.import_module, "chatbot")
        if _chatbot_module.LLM_PROVIDER == "ollama":
            await asyncio.to_thread(_chatbot_module.check_ollama)
        _runtime = await asyncio.to_thread(
            lambda: (_chatbot_module.create_llm(), _chatbot_module.create_vision_llm())
        )
    except Exception:
        # Keep health responses generic; never expose internal URLs, secrets or exception text.
        _runtime = None
    yield
    if _ocr_pool is not None:
        pool, _ocr_pool = _ocr_pool, None
        await asyncio.to_thread(pool.shutdown, wait=True, cancel_futures=True)
    _runtime = None
    _chatbot_module = None


app = FastAPI(title="LegalGPT", version="7.0", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=str(BASE / "static")), name="static")


@contextmanager
def connect():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys=ON")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with connect() as db:
        db.execute("PRAGMA journal_mode=WAL")
        db.executescript("""
        CREATE TABLE IF NOT EXISTS chats (
          id TEXT PRIMARY KEY, session_id TEXT NOT NULL,
          title TEXT NOT NULL DEFAULT 'New chat',
          created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
          updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        );
        CREATE INDEX IF NOT EXISTS idx_chats_session ON chats(session_id, updated_at);
        CREATE TABLE IF NOT EXISTS messages (
          id INTEGER PRIMARY KEY AUTOINCREMENT, chat_id TEXT NOT NULL,
          role TEXT NOT NULL CHECK(role IN ('user','assistant')),
          content TEXT NOT NULL, sources TEXT NOT NULL DEFAULT '[]',
          attachments TEXT NOT NULL DEFAULT '[]',
          status TEXT NOT NULL DEFAULT 'completed'
            CHECK(status IN ('processing','completed','failed','interrupted')),
          created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
          FOREIGN KEY(chat_id) REFERENCES chats(id) ON DELETE CASCADE
        );
        CREATE INDEX IF NOT EXISTS idx_messages_chat ON messages(chat_id, id);
        """)
        cols = {row["name"] for row in db.execute("PRAGMA table_info(messages)")}
        if "attachments" not in cols:
            db.execute("ALTER TABLE messages ADD COLUMN attachments TEXT NOT NULL DEFAULT '[]'")
        if "status" not in cols:
            db.execute("ALTER TABLE messages ADD COLUMN status TEXT NOT NULL DEFAULT 'completed'")


@app.middleware("http")
async def browser_session(request: Request, call_next):
    # Protect browser state-changing requests without breaking reverse-proxy URLs
    # (for example, Google Colab's HTTPS proxy in front of Uvicorn on port 8000).
    #
    # Modern browsers send Sec-Fetch-Site. A same-origin value is authoritative
    # for fetch/XHR requests and avoids comparing the public proxy host with the
    # internal Uvicorn host. Cross-site requests are rejected.
    if request.method in {"POST", "PUT", "PATCH", "DELETE"}:
        origin = request.headers.get("origin")
        fetch_site = request.headers.get("sec-fetch-site", "").lower()

        if fetch_site == "cross-site":
            return JSONResponse({"detail": "Cross-origin request blocked."}, status_code=403)

        if origin and fetch_site != "same-origin":
            from urllib.parse import urlsplit

            origin_host = urlsplit(origin).netloc.lower()
            # A trusted reverse proxy may forward its public host separately.
            # Compare against forwarded host, Host, and ASGI URL host; do not
            # enable wildcard CORS or accept arbitrary origins.
            forwarded_host = request.headers.get("x-forwarded-host", "")
            candidate_hosts = [
                value.strip().lower()
                for value in (forwarded_host.split(",") + [
                    request.headers.get("host", ""),
                    request.url.netloc,
                ])
                if value.strip()
            ]
            if origin_host not in candidate_hosts:
                return JSONResponse({"detail": "Cross-origin request blocked."}, status_code=403)
    session_id = _valid_session(request.cookies.get(COOKIE_NAME))
    if not session_id:
        session_id = secrets.token_hex(32)
    request.state.session_id = session_id
    response = await call_next(request)
    response.set_cookie(COOKIE_NAME, _sign_session(session_id), httponly=True,
                        secure=COOKIE_SECURE, samesite="lax", max_age=60 * 60 * 24 * 30, path="/")
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "same-origin"
    response.headers["Cache-Control"] = "no-store"
    return response


def get_runtime():
    if _runtime is None:
        raise HTTPException(503, "AI service is unavailable. Check the configured model provider and restart LegalGPT.")
    return _runtime


def extract_pdf(data: bytes) -> str:
    from pypdf import PdfReader
    reader = PdfReader(BytesIO(data))
    return "\n\n".join(f"[PDF page {i}]\n{page.extract_text() or ''}" for i, page in enumerate(reader.pages[:100], 1))


def extract_docx(data: bytes) -> str:
    from docx import Document
    doc = Document(BytesIO(data))
    parts = [p.text for p in doc.paragraphs if p.text.strip()]
    for table in doc.tables:
        for row in table.rows:
            parts.append(" | ".join(cell.text for cell in row.cells))
    return "\n".join(parts)


def extract_image_ocr(data: bytes) -> str:
    try:
        from PIL import Image
        import pytesseract
        return pytesseract.image_to_string(Image.open(BytesIO(data)).convert("RGB")).strip()
    except Exception:
        return "[OCR unavailable or no readable text detected.]"


def _ocr_worker(data: bytes) -> str:
    return extract_image_ocr(data)


def _extract_attachment(filename: str, ext: str, data: bytes):
    kind, extracted, image_url = ALLOWED[ext], "", None
    if kind == "pdf":
        extracted = extract_pdf(data)
    elif kind == "docx":
        extracted = extract_docx(data)
    elif kind == "doc":
        with tempfile.NamedTemporaryFile(suffix=".doc", dir=UPLOAD_DIR, delete=False) as tmp:
            tmp.write(data)
            temp_path = Path(tmp.name)
        try:
            result = subprocess.run(["antiword", str(temp_path)], capture_output=True, text=True,
                                    timeout=20, check=False)
            if result.returncode:
                raise ValueError("Unable to extract legacy Word document.")
            extracted = result.stdout
        finally:
            temp_path.unlink(missing_ok=True)
    else:
        mime = mimetypes.guess_type(filename)[0] or "image/jpeg"
        image_url = f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}"
    return {"name": filename, "type": kind, "size": len(data),
            "text": extracted[:MAX_TOTAL_TEXT], "image_url": image_url, "_bytes": data}


async def _read_upload(upload: UploadFile):
    filename = Path(upload.filename or "attachment").name
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED:
        await upload.close()
        raise HTTPException(400, f"Unsupported file type: {filename}.")
    data = await upload.read(MAX_FILE_BYTES + 1)
    await upload.close()
    if not data:
        raise HTTPException(400, f"{filename} is empty.")
    if len(data) > MAX_FILE_BYTES:
        raise HTTPException(413, f"{filename} exceeds the per-file upload limit.")
    return filename, ext, data


async def _process_payload(payload):
    filename, ext, data = payload
    try:
        result = await run_in_threadpool(_extract_attachment, filename, ext, data)
        if ext in {".png", ".jpg", ".jpeg", ".webp"}:
            if _ocr_pool is not None:
                text = await asyncio.get_running_loop().run_in_executor(_ocr_pool, _ocr_worker, data)
            else:
                text = await run_in_threadpool(extract_image_ocr, data)
            result["text"] = text[:MAX_TOTAL_TEXT]
        result.pop("_bytes", None)
        return result
    except FileNotFoundError as exc:
        raise HTTPException(400, "Legacy .doc support requires antiword; alternatively upload .docx.") from exc
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(400, f"Could not read {filename}. Check that the file is valid and not password protected.") from exc


async def process_uploads(files: list[UploadFile]):
    if len(files) > MAX_FILES:
        for upload in files:
            await upload.close()
        raise HTTPException(400, f"Attach up to {MAX_FILES} files per message.")
    payloads = await asyncio.gather(*(_read_upload(upload) for upload in files)) if files else []
    total_bytes = sum(len(item[2]) for item in payloads)
    if total_bytes > MAX_TOTAL_UPLOAD_BYTES:
        raise HTTPException(413, "Combined attachments exceed the total upload limit.")
    return await asyncio.gather(*(_process_payload(item) for item in payloads)) if payloads else []


async def get_chat_lock(chat_id: str) -> asyncio.Lock:
    async with _chat_locks_guard:
        return _chat_locks.setdefault(chat_id, asyncio.Lock())


async def get_search_function():
    global _search_function
    if _search_function is None:
        import importlib
        module = await asyncio.to_thread(importlib.import_module, "search_rag")
        _search_function = module.search_legal_documents
    return _search_function


def safe_sources(sources):
    keys = ("reference", "category", "description", "similarity", "retrieval_score", "retrieval_methods")
    return [{key: source.get(key) for key in keys if key in source} for source in sources]


def sse(event: str, payload: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


class ChatBody(BaseModel):
    title: str = Field(default="New chat", max_length=80)


class RenameBody(BaseModel):
    title: str = Field(min_length=1, max_length=80)


def get_chat(chat_id: str, session_id: str):
    with connect() as db:
        row = db.execute("SELECT * FROM chats WHERE id=? AND session_id=?", (chat_id, session_id)).fetchone()
    if row is None:
        raise HTTPException(404, "Chat not found")
    return row


@app.get("/")
def home():
    return FileResponse(BASE / "static" / "index.html")


@app.get("/healthz")
def health():
    # Model availability and RAG index availability are separate conditions.
    # Reporting both prevents the UI from saying only "Ready" when FAISS files
    # have not yet been built in a fresh Colab runtime.
    index_dir = BASE / "index"
    rag_index_available = all(
        (index_dir / name).is_file()
        for name in ("legal.faiss", "metadata.json", "index_config.json")
    )
    return {
        "status": "ok" if _runtime is not None else "degraded",
        "service": "LegalGPT",
        "storage": "SQLite",
        "ai_available": _runtime is not None,
        "rag_index_available": rag_index_available,
        "rag_index_setup_hint": None if rag_index_available else
            "Run `python Cleaned_data.py` and `python build_index.py` to create the legal search index.",
        "max_concurrent_generations": MAX_CONCURRENT_GENERATIONS,
    }


@app.get("/api/chats")
def list_chats(request: Request):
    with connect() as db:
        rows = db.execute("SELECT id,title,created_at,updated_at FROM chats WHERE session_id=? ORDER BY updated_at DESC",
                          (request.state.session_id,)).fetchall()
    return [dict(row) for row in rows]


@app.post("/api/chats")
def create_chat(body: ChatBody, request: Request):
    chat_id, title = uuid.uuid4().hex, body.title.strip() or "New chat"
    with connect() as db:
        db.execute("INSERT INTO chats(id,session_id,title) VALUES(?,?,?)", (chat_id, request.state.session_id, title))
    return {"id": chat_id, "title": title}


@app.patch("/api/chats/{chat_id}")
def rename_chat(chat_id: str, body: RenameBody, request: Request):
    get_chat(chat_id, request.state.session_id)
    title = body.title.strip()
    with connect() as db:
        db.execute("UPDATE chats SET title=?,updated_at=CURRENT_TIMESTAMP WHERE id=?", (title, chat_id))
    return {"id": chat_id, "title": title}


@app.delete("/api/chats/{chat_id}")
def delete_chat(chat_id: str, request: Request):
    get_chat(chat_id, request.state.session_id)
    with connect() as db:
        db.execute("DELETE FROM chats WHERE id=?", (chat_id,))
    return {"deleted": True}


@app.get("/api/chats/{chat_id}/messages")
def get_messages(chat_id: str, request: Request):
    get_chat(chat_id, request.state.session_id)
    with connect() as db:
        rows = db.execute("SELECT role,content,sources,attachments,status FROM messages WHERE chat_id=? ORDER BY id",
                          (chat_id,)).fetchall()
    return [{"role": row["role"], "content": row["content"], "sources": json.loads(row["sources"]),
             "attachments": json.loads(row["attachments"] or "[]"), "status": row["status"]} for row in rows]


@app.post("/api/chats/{chat_id}/ask")
async def ask(chat_id: str, request: Request, question: str = Form(""),
              files: list[UploadFile] = File(default=[])):
    get_chat(chat_id, request.state.session_id)
    question = question.strip()
    if len(question) > MAX_QUESTION_CHARS:
        for upload in files:
            await upload.close()
        raise HTTPException(413, f"Question exceeds the {MAX_QUESTION_CHARS}-character limit.")
    if not question and not files:
        raise HTTPException(400, "Enter a question or attach a file.")
    processed = await process_uploads(files)
    attachment_parts = []
    for item in processed:
        label = "Image" if item["type"] == "image" else "Document"
        attachment_parts.append(f"{label}: {item['name']}\n{item['text'] or '[No extractable text found]'}")
    combined_attachment_text = "\n\n".join(attachment_parts)[:MAX_TOTAL_TEXT]
    user_content = question or "Please analyse the attached file(s)."
    metadata = [{"name": x["name"], "type": x["type"], "size": x["size"]} for x in processed]
    image_urls = [x["image_url"] for x in processed if x["image_url"]]
    llm, vision_llm = get_runtime()
    if _chatbot_module is None:
        raise HTTPException(503, "AI service is unavailable. Restart LegalGPT after checking its configuration.")
    astream_legal_chatbot = _chatbot_module.astream_legal_chatbot
    validate_answer_citations = _chatbot_module.validate_answer_citations
    search_legal_documents = await get_search_function()
    chat_lock = await get_chat_lock(chat_id)

    async def generate():
        user_message_id = None
        async with chat_lock:
            semaphore = _generation_semaphore
            if semaphore is None:
                yield sse("error", {"message": "AI service is still starting. Retry shortly."})
                return
            async with semaphore:
                answer_parts, sources = [], []
                try:
                    with connect() as db:
                        rows = db.execute(
                            "SELECT role,content FROM messages WHERE chat_id=? AND status='completed' "
                            "ORDER BY id DESC LIMIT 12", (chat_id,)
                        ).fetchall()
                        history = [dict(row) for row in reversed(rows)]
                        cursor = db.execute(
                            "INSERT INTO messages(chat_id,role,content,attachments,status) VALUES(?,?,?,?,?)",
                            (chat_id, "user", user_content, json.dumps(metadata, ensure_ascii=False), "processing")
                        )
                        user_message_id = cursor.lastrowid
                    yield sse("meta", {"attachments": metadata})
                    async for chunk, found_sources in astream_legal_chatbot(
                        question or "Please analyse the attached file(s).", history,
                        search_legal_documents, llm, attachment_text=combined_attachment_text,
                        image_urls=image_urls, vision_llm=vision_llm
                    ):
                        if found_sources and not sources:
                            sources = safe_sources(found_sources)
                        if chunk:
                            answer_parts.append(chunk)
                            yield sse("token", {"text": chunk})
                    answer = "".join(answer_parts).strip()
                    invalid_sections = validate_answer_citations(answer, sources)
                    if invalid_sections:
                        warning = ("\n\nCitation verification warning: section(s) " +
                                   ", ".join(invalid_sections) +
                                   " were not present in the retrieved references. Verify them against official sources.")
                        answer += warning
                        yield sse("token", {"text": warning})
                    with connect() as db:
                        db.execute("UPDATE messages SET status='completed' WHERE id=?", (user_message_id,))
                        db.execute(
                            "INSERT INTO messages(chat_id,role,content,sources,status) VALUES(?,?,?,?,?)",
                            (chat_id, "assistant", answer, json.dumps(sources, ensure_ascii=False), "completed")
                        )
                        count = db.execute("SELECT COUNT(*) FROM messages WHERE chat_id=?", (chat_id,)).fetchone()[0]
                        if count <= 2:
                            title = (question or (metadata[0]["name"] if metadata else "New chat"))[:55]
                            db.execute("UPDATE chats SET title=?,updated_at=CURRENT_TIMESTAMP WHERE id=?", (title, chat_id))
                        else:
                            db.execute("UPDATE chats SET updated_at=CURRENT_TIMESTAMP WHERE id=?", (chat_id,))
                    yield sse("sources", {"sources": sources})
                    yield sse("done", {"status": "completed"})
                except asyncio.CancelledError:
                    if user_message_id is not None:
                        with connect() as db:
                            db.execute("UPDATE messages SET status='interrupted' WHERE id=?", (user_message_id,))
                    raise
                except Exception:
                    if user_message_id is not None:
                        with connect() as db:
                            db.execute("UPDATE messages SET status='failed' WHERE id=?", (user_message_id,))
                            db.execute(
                                "INSERT INTO messages(chat_id,role,content,status) VALUES(?,?,?,?)",
                                (chat_id, "assistant", "This response could not be completed. Check the AI provider and RAG index, then retry.", "failed")
                            )
                    yield sse("error", {"message": "AI generation failed. Check the configured AI provider and RAG index, then retry."})

    return StreamingResponse(generate(), media_type="text/event-stream", headers={
        "Cache-Control": "no-cache, no-transform", "Connection": "keep-alive", "X-Accel-Buffering": "no"
    })


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host=os.getenv("HOST", "127.0.0.1"),
                port=int(os.getenv("PORT", "8000")), reload=False)
