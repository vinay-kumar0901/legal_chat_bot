"""FAISS-backed legal record retrieval. Importing this module validates the index."""
import json
import os
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

BASE_DIR = Path(__file__).resolve().parent
INDEX_DIR = BASE_DIR / "index"
INDEX_FILE = INDEX_DIR / "legal.faiss"
METADATA_FILE = INDEX_DIR / "metadata.json"
CONFIG_FILE = INDEX_DIR / "index_config.json"
SIMILARITY_THRESHOLD = float(os.getenv("RAG_SIMILARITY_THRESHOLD", "0.20"))

missing = [str(path) for path in (INDEX_FILE, METADATA_FILE, CONFIG_FILE) if not path.is_file()]
if missing:
    raise FileNotFoundError("RAG index files are missing. Run `python Cleaned_data.py` then `python build_index.py`.\n" + "\n".join(missing))

index = faiss.read_index(str(INDEX_FILE))
with METADATA_FILE.open("r", encoding="utf-8") as file:
    documents = json.load(file)
with CONFIG_FILE.open("r", encoding="utf-8") as file:
    config = json.load(file)
if not isinstance(documents, list) or index.ntotal != len(documents):
    raise RuntimeError(f"Index/metadata mismatch: {index.ntotal} vectors vs {len(documents) if isinstance(documents, list) else 'invalid metadata'} records. Rebuild the index.")
if index.ntotal and index.d != int(config.get("embedding_dimension", index.d)):
    raise RuntimeError("Index embedding dimension does not match index_config.json. Rebuild the index.")
model = SentenceTransformer(config["embedding_model"])


def search_legal_documents(question, top_k=5):
    """Return up to top_k legal records above the configured cosine threshold."""
    if not isinstance(question, str) or not question.strip():
        return []
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
        raise ValueError("top_k must be a positive integer")
    if index.ntotal == 0:
        return []
    count = min(top_k, index.ntotal)
    embedding = model.encode([question.strip()], normalize_embeddings=True, convert_to_numpy=True)
    embedding = np.asarray(embedding, dtype=np.float32)
    scores, indices = index.search(embedding, count)
    results = []
    for score, position in zip(scores[0], indices[0]):
        if position < 0 or float(score) < SIMILARITY_THRESHOLD:
            continue
        doc = documents[int(position)]
        results.append({"reference": doc.get("reference", ""), "category": doc.get("category", ""),
                        "description": doc.get("description", ""), "similarity": float(score)})
    return results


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
