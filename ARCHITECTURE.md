# LegalGPT architecture and operational procedures

## Request and retrieval flow

```mermaid
flowchart TD
    A[Browser question and attachments] --> B[FastAPI validation and signed browser session]
    B --> C[Bounded concurrent attachment extraction]
    C --> D[Per-chat turn lock and generation semaphore]
    D --> E[Contextual follow-up query expansion]
    E --> F[FAISS dense retrieval]
    E --> G[BM25 lexical retrieval]
    F --> H[Reciprocal-rank fusion]
    G --> H
    H --> I[Cross-encoder reranking]
    I --> J[Token-budgeted evidence and chat history]
    J --> K[Configured LLM provider]
    K --> L[SSE token stream to browser]
    L --> M[Citation section check]
    M --> N[SQLite completed/failed/interrupted message status]
```

## Concurrency model

- FastAPI endpoints are asynchronous.
- PDF/DOCX/legacy DOC extraction uses Starlette's worker thread pool.
- Image OCR can use a bounded `ProcessPoolExecutor`.
- Independent attachments are processed concurrently after per-file and aggregate byte limits are checked.
- Different chats can generate concurrently up to `MAX_CONCURRENT_GENERATIONS` **per server worker process**.
- Messages within the same chat are serialized to preserve order.
- Ollama must independently be configured with compatible parallel capacity. Parallel generation consumes more RAM/VRAM.

## Retrieval model

1. `Cleaned_data.py` normalizes Unicode and whitespace and removes exact duplicate rows only.
2. `audit_legal_dataset.py` reports possible duplicate/missing reference issues for human review. It never changes legal meaning.
3. `build_index.py` pins the embedding model revision, chunks long descriptions, stores chunk/source metadata, builds normalized vectors, and atomically swaps a verified index directory.
4. `search_rag.py` performs dense FAISS and lexical BM25 retrieval, reciprocal-rank fusion, optional/configured cross-encoder reranking, then deduplicates chunks by legal reference.
5. `evaluate_rag.py` normalizes formatting-only reference differences. It does not infer that different legal titles or sections are legally equivalent.

## Security boundaries

- Browser sessions use random IDs with HMAC-signed HttpOnly cookies. This isolates browser sessions; it is **not user authentication**.
- State-changing requests reject mismatched Origin headers when supplied.
- Health output does not return exception text, model URLs, or secrets.
- Question, per-file, aggregate upload, file-count, and extracted-text limits are enforced.
- Attachment and retrieved text are escaped before being inserted into tagged prompt context and are explicitly treated as untrusted data.
- Do not deploy publicly without real user authentication, authorization, HTTPS, rate limiting, CSRF controls at the deployment boundary, secret management, retention policy, and legal/privacy review.

## Legal-data correctness

No script automatically repairs legal section mappings, changes old statutes to new statutes, or creates IPC-to-BNS equivalence. Add verified official sources, effective dates, jurisdiction, source URL, and last-verified date to the source dataset where available. Have a qualified reviewer validate mappings and citations. Rebuild the index and rerun the evaluation after every dataset/model change.
