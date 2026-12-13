"""Evaluate retrieval against human-verified references using normalized identifiers."""
from __future__ import annotations

import csv
import json
import math
import re
import unicodedata
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
EVALUATION_FILE = BASE_DIR / "evaluation_dataset.jsonl"
OUTPUT_FILE = BASE_DIR / "rag_evaluation_results.csv"
K = 5


def normalize_reference(value) -> str:
    """Normalize formatting differences without guessing statute/section equivalence."""
    value = unicodedata.normalize("NFKC", str(value or "")).lower().strip()
    value = re.sub(r"\bsection\s+no\.?\s*", "section ", value)
    value = re.sub(r"\bsec\.?\s*", "section ", value)
    value = re.sub(r"\s+", " ", value)
    value = re.sub(r"[^\w]+", " ", value, flags=re.UNICODE)
    value = re.sub(r"\s+", " ", value).strip()
    if value.startswith("the "):
        value = value[4:]
    return value


def extract_reference(item):
    if isinstance(item, str):
        return item.strip()
    if isinstance(item, dict):
        for key in ("Jurisdictional Reference", "jurisdictional_reference", "reference",
                    "legal_reference", "source", "id"):
            if item.get(key) is not None:
                return str(item[key]).strip()
        metadata = item.get("metadata", {})
        if isinstance(metadata, dict):
            for key in ("Jurisdictional Reference", "jurisdictional_reference", "reference",
                        "legal_reference", "source", "id"):
                if metadata.get(key) is not None:
                    return str(metadata[key]).strip()
    raise ValueError(f"Could not extract legal reference from result: {item!r}")


def retrieve_documents(question):
    from search_rag import search_legal_documents
    results = search_legal_documents(question, top_k=max(K, 10))
    if isinstance(results, dict):
        results = next((results[key] for key in ("sources", "results", "documents") if key in results), [])
    return [extract_reference(item) for item in (results or [])]


def precision_at_k(retrieved, relevant, k):
    return sum(normalize_reference(x) in relevant for x in retrieved[:k]) / k if k > 0 else 0.0


def recall_at_k(retrieved, relevant, k):
    if not relevant:
        return 0.0
    return sum(normalize_reference(x) in relevant for x in retrieved[:k]) / len(relevant)


def hit_rate_at_k(retrieved, relevant, k):
    return float(any(normalize_reference(x) in relevant for x in retrieved[:k]))


def reciprocal_rank(retrieved, relevant):
    for rank, item in enumerate(retrieved[:K], start=1):
        if normalize_reference(item) in relevant:
            return 1 / rank
    return 0.0


def ndcg_at_k(retrieved, relevant, k):
    dcg = sum(
        1 / math.log2(rank + 1)
        for rank, item in enumerate(retrieved[:k], start=1)
        if normalize_reference(item) in relevant
    )
    ideal_count = min(len(relevant), k)
    idcg = sum(1 / math.log2(rank + 1) for rank in range(1, ideal_count + 1))
    return dcg / idcg if idcg else 0.0


def evaluate_rag():
    if not EVALUATION_FILE.exists():
        raise FileNotFoundError(
            f"Missing {EVALUATION_FILE.name}. Copy evaluation_dataset.example.jsonl, "
            "then replace every example with human-verified questions and references."
        )
    rows = []
    with EVALUATION_FILE.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            case = json.loads(line)
            question = str(case.get("question", "")).strip()
            refs = case.get("relevant_refs")
            if not question or not isinstance(refs, list) or not refs:
                raise ValueError(f"Line {line_number}: question and non-empty relevant_refs are required.")
            relevant = {normalize_reference(ref) for ref in refs if normalize_reference(ref)}
            retrieved = retrieve_documents(question)
            p, r = precision_at_k(retrieved, relevant, K), recall_at_k(retrieved, relevant, K)
            h, mrr, ndcg = hit_rate_at_k(retrieved, relevant, K), reciprocal_rank(retrieved, relevant), ndcg_at_k(retrieved, relevant, K)
            rows.append({
                "question": question, "relevant_refs": " | ".join(refs),
                "retrieved_refs": " | ".join(retrieved),
                f"precision@{K}": p, f"recall@{K}": r,
                f"hit_rate@{K}": h, "MRR": mrr, f"nDCG@{K}": ndcg,
            })
            print(f"\nQ{line_number}: {question}\nRetrieved: {retrieved}")
            print(f"P@{K}={p:.3f} R@{K}={r:.3f} Hit={h:.3f} MRR={mrr:.3f} nDCG={ndcg:.3f}")
    if not rows:
        raise ValueError("No evaluation questions found.")
    with OUTPUT_FILE.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    metrics = [f"precision@{K}", f"recall@{K}", f"hit_rate@{K}", "MRR", f"nDCG@{K}"]
    print("\n========== FINAL RAG EVALUATION ==========")
    for metric in metrics:
        print(f"{metric}: {sum(row[metric] for row in rows) / len(rows):.4f}")
    print(f"Total questions: {len(rows)}")
    print(f"Results saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    evaluate_rag()
