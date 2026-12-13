# LegalGPT — Legal-record RAG chatbot

LegalGPT is an educational legal-information chatbot built around a user-supplied legal dataset. It provides a FastAPI web interface, browser-session chat history, attachment extraction, hybrid retrieval, optional reranking, and streamed LLM answers.

> **Legal notice:** This application provides legal information, not legal advice. Its dataset may be incomplete, inaccurate, or outdated. Verify legal provisions against current official sources and consult a qualified lawyer for consequential decisions. The software does not authenticate individual user accounts.

## Implemented capabilities

- FastAPI application with asynchronous Server-Sent Events (SSE) token streaming.
- Bounded concurrent generations across separate chats; turns in a single chat are serialized.
- Thread-pool extraction for PDF/DOCX/DOC and optional process-pool image OCR.
- Per-file, aggregate upload, file-count, question-length, and extracted-text limits.
- Signed HttpOnly browser-session cookies and same-origin checks for browser state-changing requests.
- SQLite foreign keys, WAL mode, message status (`processing`, `completed`, `failed`, `interrupted`), and chat history.
- FAISS dense retrieval combined with BM25 lexical retrieval using reciprocal-rank fusion.
- Cross-encoder reranking and chunk-level metadata with reference-level deduplication.
- Pinned Sentence Transformer embedding and reranker revisions.
- Token-budgeted prompt construction, bounded conversation history, contextual follow-up query expansion, and citation section checks.
- Ollama by default, with optional OpenAI-compatible provider support.
- Dataset quality audit and normalized retrieval evaluation.
- GitHub Actions CI for Python compilation, tests, and Ruff linting.

## Repository structure

```text
legal_chat_bot-main/
├── app.py
├── chatbot.py
├── search_rag.py
├── Cleaned_data.py
├── audit_legal_dataset.py
├── build_index.py
├── evaluate_rag.py
├── evaluation_dataset.example.jsonl
├── dataset.csv
├── dataset_cleaned.csv
├── index/
├── static/index.html
├── tests/
├── .github/workflows/
│   ├── ci.yml
│   └── replace-from-zip.yml
├── ARCHITECTURE.md
├── LegalGPT_Colab.ipynb
├── requirements.txt
├── requirements-dev.txt
├── requirements-openai.txt
└── .env.example
```

## 1. Requirements

- Python 3.10 or newer.
- Ollama installed and running for the default provider: <https://ollama.com/download>.
- Tesseract OCR installed and available on PATH for image OCR.
- `antiword` is optional and required only for legacy `.doc` files. Prefer `.docx`.
- Internet access on the first Hugging Face model download. A Hugging Face token is optional for public models, but can improve rate limits.

## 2. Configure the environment

### Windows PowerShell

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
```

Open `.env` and replace `LEGALGPT_SESSION_SECRET` with a newly generated secret:

```powershell
python -c "import secrets; print(secrets.token_hex(32))"
```

Keep `.env` private. It is excluded by `.gitignore`. Never commit provider API keys or Hugging Face tokens.

### Google Colab

Open `LegalGPT_Colab.ipynb`, upload/clone the repository, install the dependencies from `requirements.txt`, and run the notebook cells in order. Set secrets in Colab Secrets rather than notebook source cells. Colab files and local SQLite history may disappear when its runtime resets.

## 3. Prepare the legal dataset

The source CSV must contain these columns:

| Column | Meaning |
|---|---|
| `Jurisdictional Reference` | Act/section/legal identifier |
| `Type` | Category or record type |
| `Description` | Legal text or summary |

Optional provenance columns are retained in index metadata when present: `Act`, `Jurisdiction`, `Source`, `Source URL`, `Effective Date`, `Last Verified`, `Status`, and `Year`.

Run:

```powershell
python Cleaned_data.py
python audit_legal_dataset.py
```

Review `dataset_quality_audit.csv` manually. It flags missing/repeated references and repeated descriptions. A flag is not proof that a legal record is wrong. **Do not automatically merge or renumber legal sections.** A repeated description can legitimately appear in more than one section; legal reference mappings must be checked against official material.

## 4. Build the hybrid RAG index

Run:

```powershell
python build_index.py
```

The builder:
1. normalizes text and keeps different legal references separate;
2. chunks long descriptions with overlap;
3. loads the embedding model at the pinned revision in `.env.example`;
4. builds normalized FAISS vectors;
5. stores chunk/source metadata and index configuration together;
6. verifies the staged files before atomically replacing the active index.

Rebuild whenever the dataset, chunking configuration, embedding model, or embedding revision changes. Do not reuse an old FAISS index after changing the embedding model.

### Retrieval settings

- `RAG_SIMILARITY_THRESHOLD`: dense-search candidate cutoff. Calibrate against verified questions; it is not a universal setting.
- `RAG_DENSE_CANDIDATES` and `RAG_LEXICAL_CANDIDATES`: candidate counts from FAISS and BM25.
- `RAG_RRF_K`: reciprocal-rank fusion parameter.
- `RAG_RERANKER_MODEL` and `RAG_RERANKER_REVISION`: cross-encoder used to rerank fused candidates.
- `RAG_CHUNK_CHARS` and `RAG_CHUNK_OVERLAP`: chunk size and overlap.
- `EMBEDDING_BATCH_SIZE`: embedding batch size.

The default cross-encoder is a general English passage-ranking model, not a model trained specifically on Indian law. It may improve ranking, but must be measured on your own verified legal questions. If model download or memory is a problem, set `RAG_RERANKER_MODEL=` to disable reranking and compare results.

## 5. Run LegalGPT

Pull the configured Ollama model:

```powershell
ollama pull llama3.2:3b
```

Start Ollama, then run:

```powershell
uvicorn app:app --host 127.0.0.1 --port 8000
```

Open <http://127.0.0.1:8000>.

For Ollama parallel requests, configure `OLLAMA_NUM_PARALLEL=2` in the Ollama server process environment and restart Ollama. Start with `MAX_CONCURRENT_GENERATIONS=2` and monitor RAM/VRAM. The application semaphore is per Uvicorn worker process; increasing Uvicorn workers multiplies the effective concurrency and duplicates model/index resources.

### Streaming and cancellation

The browser receives token events as they are generated. The Stop button cancels the browser request. Interrupted or failed messages are marked in SQLite rather than recorded as completed answers.

### Prompt/context limits

`MAX_PROMPT_TOKENS` is a conservative character-based token approximation, not an exact provider tokenizer. `MAX_EVIDENCE_CHARS`, `MAX_HISTORY_CHARS`, and `MAX_ATTACHMENT_TEXT` further bound the prompt. For models with smaller context windows, lower these settings and `OLLAMA_NUM_CTX`.

## 6. Optional OpenAI-compatible provider

This is optional; Ollama remains the default.

```powershell
pip install -r requirements-openai.txt
```

Set these values in the private environment (not GitHub):

```text
LLM_PROVIDER=openai_compatible
OPENAI_COMPAT_BASE_URL=https://your-provider.example/v1
OPENAI_COMPAT_MODEL=your-model-name
OPENAI_API_KEY=your-secret-key
```

Use only a provider endpoint and model that you are authorized to access. Vision attachments use OCR when the selected provider does not have an Ollama vision model configured.

## 7. Attachments and limits

Supported files: PNG/JPG/JPEG/WEBP, PDF, DOCX, and optional DOC.

Defaults:
- maximum 5 files per message;
- 15 MB per file;
- 30 MB total per message;
- 4,000 characters per question;
- 30,000 characters of extracted attachment text.

PDF extraction reads up to the first 100 pages. Scanned PDFs may require a separate OCR workflow; the current PDF path extracts embedded text. Attachment contents are untrusted prompt context. Prompt delimiters and instructions reduce injection risk but are not a complete security boundary.

## 8. Retrieval evaluation

Create a real evaluation set from examples verified by a human legal reviewer:

```powershell
Copy-Item evaluation_dataset.example.jsonl evaluation_dataset.jsonl
```

Edit each JSON line. Replace every placeholder with the exact expected legal reference(s) verified from the dataset and an authoritative source. Do not leave the example placeholders.

Run:

```powershell
python evaluate_rag.py
```

The script writes `rag_evaluation_results.csv` and prints Precision@5, Recall@5, HitRate@5, MRR, and nDCG@5. Reference normalization handles formatting-only differences; it does not decide that different statute titles or section numbers are legally equivalent.

Do not claim a better score unless it was actually measured against the same verified evaluation set. Retrieval metrics do not prove legal correctness, answer faithfulness, or safety. Add more diverse questions (at least dozens, ideally 100+) before using metrics to compare retrieval settings.

## 9. Security and deployment limitations

- The signed HttpOnly cookie isolates browser sessions; it is **not account authentication**. Anyone who can access a shared public deployment may create their own session. It does not provide user identity or account recovery.
- Do not expose this development server publicly without real authentication, authorization, HTTPS, deployment-level rate limiting, CSRF protection, secret management, access controls, and a data-retention/privacy policy.
- Set `COOKIE_SECURE=true` behind HTTPS.
- Set a strong persistent `LEGALGPT_SESSION_SECRET` consistently across all application workers.
- Health output is intentionally generic and does not return exception messages or secret configuration.
- SQLite is suitable for this single-instance/local deployment pattern. For multiple hosts or high write concurrency, use a managed database and a deliberately designed migration strategy.

## 10. Legal freshness and statute mapping

The software preserves optional provenance/effective-date fields if they exist in the CSV. It does not independently crawl official law sources, verify whether an Act is current, or automatically map IPC provisions to BNS provisions (or map other repealed/amended laws). Such mappings require a verified, jurisdiction-specific source and legal review. Add source URLs, jurisdiction, effective dates, and last-verified dates to the dataset; keep old and new provisions distinct unless a qualified reviewer confirms the mapping.

## 11. Tests and lint

Install development dependencies and run:

```powershell
pip install -r requirements-dev.txt
python -m compileall -q .
python -m pytest -q
ruff check .
```

GitHub Actions runs these checks on pushes and pull requests to `main`.

## 12. GitHub upload using the ZIP replacement workflow

1. Extract this ZIP locally and verify it contains the top-level folder `legal_chat_bot-main/`.
2. Create a ZIP named exactly `LegalGPT_GitHub_Updated.zip` containing that top-level folder.
3. Upload `LegalGPT_GitHub_Updated.zip` to the root of your GitHub repository.
4. Open **Actions → Replace repository from updated ZIP → Run workflow**, select `main`, then run.
5. The workflow preserves `.github/workflows/replace-from-zip.yml`, Docker files, and common logging files while copying the new CI workflow and application files.
6. The workflow removes the uploaded ZIP from the repository after extraction.
7. Open the resulting commit and then confirm that the **LegalGPT CI** workflow passes.

Review the Actions log and repository diff before relying on the result. The replacement workflow does not run the application or prove that Ollama is available.

## 13. Project media and licensing

`VIDEO_DEMO_SCRIPT.md` is a suggested recording outline. Add real screenshots/GIFs only after validating the running application. No license is selected by this project; choose and add a license only after confirming that you have the rights to publish the source code and dataset. The upstream embedding/reranker model licenses and your dataset's redistribution rights must also be reviewed.

## Troubleshooting

**Ollama unavailable:** start Ollama, run `ollama list`, verify the configured model, then restart Uvicorn.

**Missing/mismatched index:** run `python Cleaned_data.py` and `python build_index.py`.

**Slow first request:** the embedding and reranker models may download on first retrieval. A Hugging Face token can improve public Hub rate limits; store it as `HF_TOKEN` in the environment or Colab Secrets, never in source code.

**Poor retrieval metrics:** audit the dataset, verify the ground-truth references, increase evaluation question coverage, and compare dense-only, hybrid, and reranked results. Do not tune against a mislabeled evaluation set.

**Image OCR returns no text:** install Tesseract and check that it is on PATH.

**Legacy DOC upload fails:** install `antiword` or convert the file to DOCX.

## Technology

Python · FastAPI · Ollama · LangChain · Sentence Transformers · FAISS · BM25 · CrossEncoder · SQLite · Pandas · NumPy · Tesseract OCR · HTML/CSS/JavaScript · Google Colab

## If the Send button appears not to submit a question (Google Colab)

The web interface now reports errors that occur while creating the first chat, opening the
streaming request, or parsing the streamed response. The status area also distinguishes an
available Ollama model from a missing FAISS index.

1. Refresh the Colab proxy tab after restarting the FastAPI server.
2. Check the status text at the top-right. If it says the RAG index is missing, run:
   `python Cleaned_data.py` followed by `python build_index.py` from the project directory.
3. Confirm `/healthz` reports `ai_available: true` and `rag_index_available: true`.
4. Enter a question and click the green Send button once. The question should appear immediately,
   followed by a Thinking/search status and streamed answer tokens.
5. If the status shows an error, read the visible message and the Colab server cell output.

The frontend now catches chat-creation failures instead of allowing an unhandled JavaScript
rejection to leave the typed question sitting in the composer with no explanation.


### Google Colab: "Cross-origin request blocked"

The Colab browser URL is an HTTPS reverse-proxy URL, while Uvicorn listens on
`0.0.0.0:8000` inside the runtime. Do not add wildcard CORS (`allow_origins=["*"]`)
for this setup. The browser frontend calls relative `/api/...` URLs on the same
public origin. The middleware uses the browser's `Sec-Fetch-Site: same-origin`
signal and checks forwarded/host headers for other requests, so it does not
mistake Colab's public proxy hostname for Uvicorn's internal hostname.

After updating the repository:
1. Restart the Colab runtime or stop the old Uvicorn process.
2. Start the server again using the notebook's `--host 0.0.0.0 --port 8000` command.
3. Reopen the URL returned by `google.colab.kernel.proxyPort(8000)`.
4. Hard-refresh the page (Ctrl+Shift+R / Cmd+Shift+R).
5. Check `/healthz` in the browser; it should return JSON. Then create a new chat
   and submit a short test question.

If the issue remains, inspect the response to `POST /api/chats` in browser
Developer Tools → Network. A 403 indicates the origin guard still rejected the
request; a 5xx indicates a backend startup/provider problem instead.
