# Review implementation matrix

Scope: applicable recommendations from the project review discussed in this conversation. Docker files and logging implementation are intentionally not changed.

| Review area | Included update | Status / boundary |
|---|---|---|
| C1 event-loop blocking | Async SSE; FAISS/model work is moved to a worker thread; bounded concurrency; OCR process pool lifecycle | Implemented in code; load testing still required |
| C2 public index refresh | No public index-rebuild endpoint; rebuild remains a local/Colab command | Implemented |
| C3 context overflow | Prompt/history/evidence/attachment budgets and truncation | Improved; token count is a conservative character approximation, not provider tokenizer-exact |
| C4 session isolation | Random HMAC-signed HttpOnly cookie and same-origin check | Improved; this is not user authentication |
| I1 upload limits | Per-file, aggregate bytes, file count, extracted text limits | Implemented |
| I2 SQLite foreign keys | Foreign keys enabled on every connection; WAL mode | Implemented |
| I3 failed generation persistence | Message status for processing/completed/failed/interrupted | Implemented |
| I4 import/startup side effects | Lazy RAG index/model loading; process pool created/closed in FastAPI lifespan | Implemented; run tests in deployment environment |
| I5 error leakage | Generic health and streamed error messages | Implemented for these endpoints |
| I7 question length | Configurable 4,000-character limit | Implemented |
| I8 cleanup/configuration | Environment-backed settings, explicit helpers, safe temporary-file cleanup | Improved; further code review may identify refinements |
| Index reproducibility | Pinned embedding revision and stored config revision | Implemented |
| Long legal descriptions | Overlapping chunking with source row/chunk metadata | Implemented |
| Configurable batch size | `EMBEDDING_BATCH_SIZE` | Implemented |
| Duplicate handling | Unicode/whitespace normalization and exact-row deduplication; distinct legal references are retained | Implemented |
| Atomic index replacement | Staging, verification, backup/restore, cleanup | Implemented |
| Follow-up questions | Rule-based contextual query expansion using previous user/assistant context | Improved; not a separate LLM query-condensation model |
| Similarity threshold | Configurable dense-search threshold | Implemented |
| Hybrid retrieval | FAISS dense + BM25 lexical + reciprocal-rank fusion | Implemented |
| Reranking | Configurable pinned CrossEncoder reranker | Implemented; general English model, not Indian-law fine-tuned |
| Attachment prompt injection | HTML escaping and explicit untrusted-data instructions | Improved; no prompt-only mitigation is a complete security boundary |
| Citation validation | Warns when section numbers in generated text are absent from retrieved references | Partial by design; not full citation/legal correctness verification |
| LLM provider abstraction | Ollama default and optional OpenAI-compatible LangChain provider | Implemented; optional package/API key required |
| Legal freshness | Preserves optional jurisdiction/source/effective-date/last-verified metadata | Partial; dataset must be populated and verified by humans |
| IPC-to-BNS / statute mapping | No automatic mapping is fabricated | Not implemented without an authoritative mapping source and legal review |
| RAG evaluation | Formatting-normalized reference matching, example JSONL template, CSV output | Implemented; real benchmark must be run with human-verified ground truth |
| README metrics | Instructions explain how to run and report actual metrics | No scores are claimed because the benchmark has not been rerun |
| Architecture diagram | Mermaid architecture documentation | Implemented |
| Screenshots/GIF | Demo script retained | Not generated; add genuine screenshots after live testing |
| License | No license file added | Requires repository owner's choice and dataset redistribution review |
| GitHub CI | Compile, pytest, Ruff workflow | Added; verify GitHub Actions result |
| Docker and logging | Existing deployment/logging files excluded from replacement | Intentionally untouched |

## Required post-upload verification

1. Rebuild the index because the old pre-chunking index is intentionally omitted.
2. Review `dataset_quality_audit.csv` and correct only confirmed data errors.
3. Populate `evaluation_dataset.jsonl` with exact human-verified references.
4. Run `python evaluate_rag.py`; preserve the output and compare with the previous baseline.
5. Run pytest and Ruff locally or confirm the GitHub CI workflow.
6. Test Ollama, streaming, cancellation, attachments, and multiple separate chats in the target runtime.
7. Do not describe the system as production-secure until real authentication, authorization, HTTPS, rate limiting, and deployment privacy controls are in place.
