"""LegalGPT FastAPI application with cookie-scoped chat sessions."""
from __future__ import annotations

import base64
import json
import mimetypes
import os
import sqlite3
import subprocess
import tempfile
import threading
import uuid
from contextlib import asynccontextmanager, contextmanager
from io import BytesIO
from pathlib import Path

from fastapi import FastAPI, HTTPException, UploadFile, File, Form, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

BASE = Path(__file__).resolve().parent
DB_PATH = Path(os.getenv("LEGALGPT_DB_PATH", str(BASE / "legalgpt.sqlite3")))
UPLOAD_DIR = BASE / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
MAX_FILE_BYTES = int(os.getenv("MAX_FILE_BYTES", str(15 * 1024 * 1024)))
MAX_FILES = int(os.getenv("MAX_FILES", "5"))
MAX_TOTAL_TEXT = int(os.getenv("MAX_ATTACHMENT_TEXT", "60000"))
COOKIE_NAME = "legalgpt_sid"
COOKIE_SECURE = os.getenv("COOKIE_SECURE", "false").lower() == "true"
ALLOWED = {".png": "image", ".jpg": "image", ".jpeg": "image", ".webp": "image", ".pdf": "pdf", ".docx": "docx", ".doc": "doc"}

@asynccontextmanager
async def lifespan(application):
    global _runtime, _runtime_error
    init_db()
    try:
        from chatbot import check_ollama, create_llm, create_vision_llm
        check_ollama()
        _runtime = (create_llm(), create_vision_llm())
        _runtime_error = None
    except Exception as exc:
        _runtime_error = f"{type(exc).__name__}: {exc}"
    yield


app = FastAPI(title="LegalGPT", version="5.0", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=str(BASE / "static")), name="static")
_llm_lock = threading.Lock()
_runtime = None
_runtime_error = None


@contextmanager
def connect():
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
          attachments TEXT NOT NULL DEFAULT '[]', created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
          FOREIGN KEY(chat_id) REFERENCES chats(id) ON DELETE CASCADE
        );
        CREATE INDEX IF NOT EXISTS idx_messages_chat ON messages(chat_id, id);
        """)
        cols = {row["name"] for row in db.execute("PRAGMA table_info(messages)")}
        if "attachments" not in cols:
            db.execute("ALTER TABLE messages ADD COLUMN attachments TEXT NOT NULL DEFAULT '[]'")



@app.middleware("http")
async def browser_session(request: Request, call_next):
    sid = request.cookies.get(COOKIE_NAME)
    if not sid or len(sid) != 64 or any(ch not in "0123456789abcdef" for ch in sid):
        sid = uuid.uuid4().hex + uuid.uuid4().hex
    request.state.session_id = sid
    response = await call_next(request)
    response.set_cookie(COOKIE_NAME, sid, httponly=True, secure=COOKIE_SECURE,
                        samesite="lax", max_age=60 * 60 * 24 * 30, path="/")
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "same-origin"
    return response


def get_runtime():
    if _runtime is None:
        raise HTTPException(503, "Ollama is unavailable. Start Ollama, pull the configured model, and restart LegalGPT.")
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


async def process_upload(upload: UploadFile):
    filename = Path(upload.filename or "attachment").name
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED:
        raise HTTPException(400, f"Unsupported file type: {filename}. Use PNG/JPG/WEBP, PDF, DOCX or DOC.")
    data = await upload.read(MAX_FILE_BYTES + 1)
    await upload.close()
    if not data:
        raise HTTPException(400, f"{filename} is empty.")
    if len(data) > MAX_FILE_BYTES:
        raise HTTPException(413, f"{filename} exceeds the {MAX_FILE_BYTES // (1024 * 1024)} MB per-file limit.")
    kind, extracted, image_url = ALLOWED[ext], "", None
    try:
        if kind == "pdf":
            extracted = extract_pdf(data)
        elif kind == "docx":
            extracted = extract_docx(data)
        elif kind == "doc":
            with tempfile.NamedTemporaryFile(suffix=".doc", dir=UPLOAD_DIR, delete=False) as tmp:
                tmp.write(data)
                temp_path = Path(tmp.name)
            try:
                result = subprocess.run(["antiword", str(temp_path)], capture_output=True, text=True, timeout=20, check=False)
                if result.returncode:
                    raise ValueError("antiword could not read this document")
                extracted = result.stdout
            finally:
                temp_path.unlink(missing_ok=True)
        else:
            mime = mimetypes.guess_type(filename)[0] or "image/jpeg"
            image_url = f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}"
            extracted = extract_image_ocr(data)
    except FileNotFoundError as exc:
        raise HTTPException(400, "Legacy .doc support requires antiword; alternatively upload a .docx file.") from exc
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(400, f"Could not read {filename}. Check that the file is valid and not password protected.") from exc
    return {"name": filename, "type": kind, "size": len(data), "text": extracted[:MAX_TOTAL_TEXT], "image_url": image_url}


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
    return {"status": "ok" if _runtime is not None else "degraded", "service": "LegalGPT", "storage": "SQLite", "ollama_available": _runtime is not None, "detail": _runtime_error}


@app.get("/api/chats")
def list_chats(request: Request):
    with connect() as db:
        rows = db.execute("SELECT id,title,created_at,updated_at FROM chats WHERE session_id=? ORDER BY updated_at DESC", (request.state.session_id,)).fetchall()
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
        rows = db.execute("SELECT role,content,sources,attachments FROM messages WHERE chat_id=? ORDER BY id", (chat_id,)).fetchall()
    return [{"role": row["role"], "content": row["content"], "sources": json.loads(row["sources"]), "attachments": json.loads(row["attachments"] or "[]")} for row in rows]


@app.post("/api/chats/{chat_id}/ask")
async def ask(chat_id: str, request: Request, question: str = Form(""), files: list[UploadFile] = File(default=[])):
    get_chat(chat_id, request.state.session_id)
    question = question.strip()
    if len(files) > MAX_FILES:
        raise HTTPException(400, f"Attach up to {MAX_FILES} files per message.")
    if not question and not files:
        raise HTTPException(400, "Enter a question or attach a file.")
    processed = []
    try:
        for upload in files:
            processed.append(await process_upload(upload))
        attachment_text = []
        for item in processed:
            label = "Image" if item["type"] == "image" else "Document"
            attachment_text.append(f"{label}: {item['name']}\n{item['text'] or '[No extractable text found]'}")
        combined_attachment_text = "\n\n".join(attachment_text)[:MAX_TOTAL_TEXT]
        user_content = question or "Please analyse the attached file(s)."
        if attachment_text:
            user_content += "\n\n[ATTACHED FILE CONTENT]\n" + combined_attachment_text
        metadata = [{"name": x["name"], "type": x["type"], "size": x["size"]} for x in processed]
        image_urls = [x["image_url"] for x in processed if x["image_url"]]
        with connect() as db:
            rows = db.execute("SELECT role,content FROM messages WHERE chat_id=? ORDER BY id DESC LIMIT 12", (chat_id,)).fetchall()
            history = [dict(row) for row in reversed(rows)]
        from chatbot import ask_legal_chatbot
        from search_rag import search_legal_documents
        llm, vision_llm = get_runtime()
        with _llm_lock:
            answer, sources = await run_in_threadpool(ask_legal_chatbot, question or "Please analyse the attached file(s).", history, search_legal_documents, llm,
                                                       attachment_text=combined_attachment_text, image_urls=image_urls, vision_llm=vision_llm)
        safe_sources = [{key: source.get(key) for key in ("reference", "category", "description", "similarity")} for source in sources]
        with connect() as db:
            db.execute("INSERT INTO messages(chat_id,role,content,attachments) VALUES(?,?,?,?)", (chat_id, "user", user_content, json.dumps(metadata, ensure_ascii=False)))
            db.execute("INSERT INTO messages(chat_id,role,content,sources) VALUES(?,?,?,?)", (chat_id, "assistant", str(answer), json.dumps(safe_sources, ensure_ascii=False)))
            count = db.execute("SELECT COUNT(*) FROM messages WHERE chat_id=?", (chat_id,)).fetchone()[0]
            if count <= 2:
                title = (question or (metadata[0]["name"] if metadata else "New chat"))[:55]
                db.execute("UPDATE chats SET title=?,updated_at=CURRENT_TIMESTAMP WHERE id=?", (title, chat_id))
            else:
                db.execute("UPDATE chats SET updated_at=CURRENT_TIMESTAMP WHERE id=?", (chat_id,))
        return {"answer": str(answer), "sources": safe_sources, "attachments": metadata}
    except HTTPException:
        raise
    except Exception as exc:
        # The user turn is persisted only after successful generation, so failed requests can be retried.
        raise HTTPException(503, f"AI request failed ({type(exc).__name__}). Check the Ollama service and RAG index.") from exc
    finally:
        for upload in files:
            await upload.close()
