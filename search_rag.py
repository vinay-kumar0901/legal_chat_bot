"""Lazy-loaded hybrid legal retrieval: dense FAISS + lexical BM25 + optional reranking.

No model/index is loaded at import time. This keeps API startup responsive and makes
resource ownership explicit. The public search_legal_documents(question, top_k=5)
interface remains backward-compatible.
"""
from __future__ import annotations

import json
import math
import os
import re
import threading
from collections import Counter
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
INDEX_DIR = BASE_DIR / "index"
INDEX_FILE = INDEX_DIR / "legal.faiss"
METADATA_FILE = INDEX_DIR / "metadata.json"
CONFIG_FILE = INDEX_DIR / "index_config.json"

SIMILARITY_THRESHOLD = float(os.getenv("RAG_SIMILARITY_THRESHOLD", "0.20"))
DENSE_CANDIDATES = max(10, int(os.getenv("RAG_DENSE_CANDIDATES", "30")))
LEXICAL_CANDIDATES = max(10, int(os.getenv("RAG_LEXICAL_CANDIDATES", "30")))
RRF_K = max(1, int(os.getenv("RAG_RRF_K", "60")))
RERANKER_NAME = os.getenv("RAG_RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L6-v2").strip()
RERANKER_TOP_N = max(1, int(os.getenv("RAG_RERANKER_TOP_N", "20")))
RERANKER_REVISION = os.getenv("RAG_RERANKER_REVISION", "36ab6bed23aef983909fa6d797e1339c3669d5b1").strip()

_lock = threading.RLock()
_rerank_lock = threading.Lock()
_index = None
_documents = None
_config = None
_model = None
_cross_encoder = None
_bm25 = None
_np = None


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", (text or "").lower())


def _load():
    global _index, _documents, _config, _model, _cross_encoder, _bm25, _np
    with _lock:
        if _index is not None:
            return
        import faiss
        import numpy as np
        from sentence_transformers import SentenceTransformer, CrossEncoder
        missing = [str(p) for p in (INDEX_FILE, METADATA_FILE, CONFIG_FILE) if not p.is_file()]
        if missing:
            raise FileNotFoundError(
                "RAG index files are missing. Run `python Cleaned_data.py` then "
                "`python build_index.py`.\n" + "\n".join(missing)
            )
        index = faiss.read_index(str(INDEX_FILE))
        with METADATA_FILE.open("r", encoding="utf-8") as file:
            documents = json.load(file)
        with CONFIG_FILE.open("r", encoding="utf-8") as file:
            config = json.load(file)
        if not isinstance(documents, list) or index.ntotal != len(documents):
            raise RuntimeError(
                f"Index/metadata mismatch: {index.ntotal} vectors vs "
                f"{len(documents) if isinstance(documents, list) else 'invalid metadata'} records."
            )
        if index.ntotal and index.d != int(config.get("embedding_dimension", index.d)):
            raise RuntimeError("Index embedding dimension does not match index_config.json.")
        model_name = config.get("embedding_model")
        if not model_name:
            raise RuntimeError("index_config.json does not specify embedding_model.")
        model_kwargs = {}
        revision = config.get("embedding_model_revision")
        if revision:
            model_kwargs["revision"] = revision
        model = SentenceTransformer(model_name, **model_kwargs)
        tokenized = [_tokenize(d.get("text") or " ".join(
            [d.get("reference", ""), d.get("category", ""), d.get("description", "")]
        )) for d in documents]
        # BM25 is implemented locally to avoid another runtime dependency.
        bm25 = _BM25(tokenized)
        cross_encoder = None
        if RERANKER_NAME:
            cross_encoder = CrossEncoder(RERANKER_NAME, revision=RERANKER_REVISION or None)
        _index, _documents, _config = index, documents, config
        _model, _bm25, _cross_encoder = model, bm25, cross_encoder
        _np = np


class _BM25:
    """Small BM25 implementation suitable for a local legal-record corpus."""
    def __init__(self, corpus: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.corpus = corpus
        self.k1, self.b = k1, b
        self.lengths = [len(doc) for doc in corpus]
        self.avgdl = sum(self.lengths) / max(1, len(self.lengths))
        self.term_freqs = [Counter(doc) for doc in corpus]
        self.df = Counter()
        for terms in corpus:
            self.df.update(set(terms))
        self.n = len(corpus)

    def scores(self, query: str) -> list[float]:
        terms = _tokenize(query)
        output = []
        for tf, dl in zip(self.term_freqs, self.lengths):
            score = 0.0
            for term in terms:
                freq = tf.get(term, 0)
                if not freq:
                    continue
                idf = math.log(1 + (self.n - self.df.get(term, 0) + 0.5) /
                               (self.df.get(term, 0) + 0.5))
                denom = freq + self.k1 * (1 - self.b + self.b * dl / max(1.0, self.avgdl))
                score += idf * freq * (self.k1 + 1) / denom
            output.append(score)
        return output


def _doc_text(doc: dict) -> str:
    return doc.get("text") or (
        f"Legal reference: {doc.get('reference', '')}\n"
        f"Category: {doc.get('category', '')}\n"
        f"Description: {doc.get('description', '')}"
    )


def search_legal_documents(question: str, top_k: int = 5):
    """Return ranked legal records using reciprocal-rank fusion and optional cross-encoder."""
    if not isinstance(question, str) or not question.strip():
        return []
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
        raise ValueError("top_k must be a positive integer")
    _load()
    if not _documents:
        return []

    q = question.strip()
    dense_n = min(DENSE_CANDIDATES, len(_documents))
    vector = _np.asarray(
        _model.encode([q], normalize_embeddings=True, convert_to_numpy=True),
        dtype=_np.float32,
    )
    dense_scores, dense_ids = _index.search(vector, dense_n)
    dense_rank = {}
    for rank, (score, doc_id) in enumerate(zip(dense_scores[0], dense_ids[0]), start=1):
        if doc_id >= 0 and float(score) >= SIMILARITY_THRESHOLD:
            dense_rank[int(doc_id)] = (rank, float(score))

    lexical_scores = _bm25.scores(q)
    lexical_ids = sorted(range(len(lexical_scores)), key=lambda i: lexical_scores[i], reverse=True)
    lexical_rank = {
        int(doc_id): (rank, float(lexical_scores[doc_id]))
        for rank, doc_id in enumerate(lexical_ids[:LEXICAL_CANDIDATES], start=1)
        if lexical_scores[doc_id] > 0
    }

    candidates = set(dense_rank) | set(lexical_rank)
    fused = []
    for doc_id in candidates:
        score = 0.0
        if doc_id in dense_rank:
            score += 1.0 / (RRF_K + dense_rank[doc_id][0])
        if doc_id in lexical_rank:
            score += 1.0 / (RRF_K + lexical_rank[doc_id][0])
        fused.append((doc_id, score))
    fused.sort(key=lambda pair: pair[1], reverse=True)
    fused = fused[:max(top_k, RERANKER_TOP_N if _cross_encoder else top_k)]

    if _cross_encoder and fused:
        pairs = [(q, _doc_text(_documents[doc_id])) for doc_id, _ in fused]
        with _rerank_lock:
            scores = _cross_encoder.predict(pairs)
        fused = sorted(
            [(doc_id, float(score)) for (doc_id, _), score in zip(fused, scores)],
            key=lambda pair: pair[1], reverse=True,
        )

    results = []
    seen_references = set()
    for doc_id, final_score in fused:
        doc = _documents[doc_id]
        reference_key = re.sub(r"\W+", " ", str(doc.get("reference", "")).lower()).strip()
        if reference_key in seen_references:
            continue
        seen_references.add(reference_key)
        results.append({
            "reference": doc.get("reference", ""),
            "category": doc.get("category", ""),
            "description": doc.get("description", ""),
            "similarity": float(dense_rank.get(doc_id, (None, 0.0))[1]),
            "retrieval_score": float(final_score),
            "retrieval_methods": [
                method for method, ranks in (("dense", dense_rank), ("bm25", lexical_rank))
                if doc_id in ranks
            ],
        })
        if len(results) >= top_k:
            break
    return results


def reload_index():
    """Clear lazy caches; next search reloads index and models."""
    global _index, _documents, _config, _model, _cross_encoder, _bm25, _np
    with _lock:
        _index = _documents = _config = _model = _cross_encoder = _bm25 = _np = None


if __name__ == "__main__":
    print("Legal RAG Search — type 'exit' to stop.")
    while True:
        question = input("\nEnter your legal question: ").strip()
        if question.lower() in {"exit", "quit"}:
            break
        for number, result in enumerate(search_legal_documents(question), 1):
            print(f"\n--- Result {number} ---")
            print("Reference:", result["reference"])
            print("Category:", result["category"])
            print("Description:", result["description"])
            print("Cosine similarity:", round(result["similarity"], 4))
