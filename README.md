# LegalGPT — Local Legal-Record RAG Chatbot

LegalGPT is an educational retrieval-augmented chatbot that searches a supplied legal-record dataset and uses a locally hosted Ollama model to explain retrieved material. It includes a FastAPI web interface, SQLite chat history, and image/PDF/Word attachment extraction.

> **Important:** This project provides legal information, not legal advice. The supplied dataset may be incomplete or outdated. Verify consequential matters against current official sources and consult a qualified lawyer. The application does not authenticate individual user accounts.

## Features

- FAISS vector retrieval over the records in `dataset.csv`.
- Ollama-powered answers; no OpenAI API key is required.
- Browser chat history stored in SQLite and partitioned by an HttpOnly browser-session cookie.
- PNG/JPG/JPEG/WEBP OCR, PDF text extraction, DOCX extraction, and optional legacy DOC extraction with `antiword`.
- Optional Ollama vision model for image understanding beyond OCR.
- Retrieval threshold configurable through `RAG_SIMILARITY_THRESHOLD`.
- ChatGPT-style token streaming in the browser using Server-Sent Events (SSE).
- Bounded concurrent generation across separate chats, with turns serialized within each chat.
- Concurrent attachment extraction using worker threads, plus a configurable process pool for CPU-heavy image OCR.
- Stop-generation control and explicit stream error handling.
- Local command-line chatbot and dataset/index rebuild scripts.

## Project files

```text
legal_chat_bot-main/
├── app.py                    # FastAPI application and cookie-scoped chat API
├── chatbot.py                # Ollama integration, prompt construction, terminal chat
├── search_rag.py             # FAISS retrieval
├── Cleaned_data.py           # Source CSV cleanup
├── build_index.py            # Builds the FAISS index and metadata together
├── evaluate_rag.py           # Retrieval evaluation utility
├── dataset.csv               # Source legal dataset
├── dataset_cleaned.csv       # Generated cleaned dataset
├── index/                    # Generated FAISS index and metadata
├── static/index.html         # Browser UI
├── LegalGPT_Colab.ipynb      # Colab setup notebook
├── requirements.txt
├── requirements-web.txt
├── requirements-dev.txt
├── .env.example
└── README.md
```

## 1. Prerequisites

- Python 3.10 or newer.
- Ollama installed and running: https://ollama.com/download
- The model configured in `.env` downloaded in Ollama.
- Tesseract OCR installed and available on PATH for image OCR.
- `antiword` is optional and required only for legacy `.doc` files. Prefer `.docx` where possible.

## 2. Configure

Copy `.env.example` to `.env` and adjust the model settings:

```powershell
Copy-Item .env.example .env
ollama pull llama3.2:3b
```

The default settings use `llama3.2:3b` at `http://localhost:11434`. If you change `OLLAMA_MODEL`, pull that exact model first. Set `OLLAMA_VISION_MODEL` only if you have downloaded a compatible vision model.

`MAX_CONCURRENT_GENERATIONS=2` limits simultaneous model generations per FastAPI worker. Start at 2 and increase only after measuring available RAM/VRAM. `OCR_PROCESS_WORKERS=1` runs image OCR in a separate process; set it to `0` to disable the process pool. PDF/DOCX extraction is dispatched to worker threads. These settings improve responsiveness and throughput; they do not guarantee that one model response itself generates faster.

`COOKIE_SECURE=false` is suitable for local HTTP development. Set it to `true` when the application is served over HTTPS. Do not expose this application publicly without adding real authentication, authorization, CSRF protections, HTTPS, rate limits, and appropriate data-retention controls. A browser cookie separates browser sessions; it is not account-level authentication.

## 3. Install dependencies

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

For development and tests:

```powershell
pip install -r requirements-dev.txt
```

## 4. Build or refresh the legal search index

Place the source file at `dataset.csv`. It must contain these exact columns:

| Column | Purpose |
|---|---|
| `Jurisdictional Reference` | Legal reference or identifier |
| `Type` | Record category/type |
| `Description` | Legal-record description |

Then run:

```powershell
python Cleaned_data.py
python build_index.py
```

The builder writes a complete staging index, verifies it, and then switches it into place so the FAISS vectors and metadata are kept together. Rebuild the index whenever the source dataset or embedding model changes. The first build downloads the configured Sentence Transformers model.

## 5. Start the web application

```powershell
uvicorn app:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000. The browser receives generated answer chunks as they are produced (SSE), instead of waiting for the complete answer. Separate chats can generate concurrently up to `MAX_CONCURRENT_GENERATIONS`; messages within the same chat are processed in order. The `/healthz` endpoint reports whether the Ollama model was available when the server started. If Ollama was unavailable, start it and restart the FastAPI process.

**Ollama server parallelism:** The application semaphore limits how many generations it submits, but Ollama must also be configured to run them in parallel. Set `OLLAMA_NUM_PARALLEL=2` in the environment of the Ollama server process before starting/restarting Ollama. On Windows, close Ollama completely, set the environment variable in Windows environment settings (or launch the server from a terminal with that variable set), then restart it. On a Linux/Colab shell, export it before `ollama serve`. Ollama may queue requests if its own parallel capacity is lower than the application limit. Parallel generations consume additional RAM/VRAM; begin with 2 and monitor resource use.

Chat records are stored in `legalgpt.sqlite3` beside the application by default. Set `LEGALGPT_DB_PATH` to use another path. Back up this database if you need to retain chat history. In Colab, the runtime filesystem is temporary and may be erased when the runtime resets.

## 6. Run the terminal chatbot

```powershell
python chatbot.py
```

Commands: `refresh`, `clear`, `sources`, and `exit`. The terminal session history is kept in memory only. `refresh` runs the CSV cleaner and index builder locally; the web API intentionally does not expose a public index-rebuild endpoint.

## 7. Attachments

| Type | Processing |
|---|---|
| PNG/JPG/JPEG/WEBP | Tesseract OCR; optional Ollama vision model |
| PDF | Text extraction from up to the first 100 pages |
| DOCX | Paragraph and table text extraction |
| DOC | `antiword` if installed |

Defaults: up to 5 files per message and 15 MB per file. Independent files are extracted concurrently; blocking document extraction uses threads and image OCR can use separate processes. Adjust `MAX_FILES`, `MAX_FILE_BYTES`, and `MAX_ATTACHMENT_TEXT` in `.env` if required. OCR and extracted text can be incomplete; scanned PDFs may require OCR software beyond the current PDF text extractor.

Uploaded file content is treated as untrusted context in the model prompt. This reduces prompt-injection risk but is not a security boundary or a guarantee that a model cannot be manipulated. Do not upload confidential documents to shared/public deployments.

## 8. Retrieval evaluation

`evaluate_rag.py` expects an `evaluation_dataset.jsonl` file containing verified test questions and relevant legal references. Create that file from human-checked examples before running evaluation. Do not report benchmark scores until the evaluation has actually run against your dataset. Retrieval metrics do not by themselves measure answer faithfulness, legal correctness, or safety.

The similarity threshold in `.env` is a starting setting, not a universal value. Calibrate it against representative relevant and irrelevant queries before production use.

## 9. Google Colab

Open `LegalGPT_Colab.ipynb` in Google Colab and execute its cells in order. The notebook may require adjustments if Colab changes its runtime, package versions, Ollama installation process, or proxy service. Temporary proxy URLs work only while the runtime and server remain active; they are not permanent hosting.

## Troubleshooting

**Ollama unavailable** — Start the Ollama application, run `ollama list`, confirm the configured model is installed, then restart Uvicorn.

**Missing or mismatched index** — Run `python Cleaned_data.py` followed by `python build_index.py`.

**No search results** — Check that the dataset columns contain useful legal references and descriptions. Temporarily lower `RAG_SIMILARITY_THRESHOLD` for evaluation, then calibrate it rather than leaving an untested value in production.

**Image OCR returns no text** — Confirm Tesseract is installed and on PATH; use a clear, high-resolution image.

**Legacy DOC upload fails** — Install `antiword` or convert the file to DOCX.

## Technology

Python · FastAPI · Ollama · LangChain Ollama · Sentence Transformers · FAISS · SQLite · Pandas · NumPy · Tesseract OCR · HTML/CSS/JavaScript · Google Colab

## Demo

See `VIDEO_DEMO_SCRIPT.md` for a suggested walkthrough. Update the demo recording after validating the application in your target environment.

## Run automated tests

After installing `requirements-dev.txt`, run:

```powershell
python -m pytest -q
```
