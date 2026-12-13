"""Build a reproducible, chunked FAISS index from dataset_cleaned.csv."""
from __future__ import annotations

import json
import os
import re
import shutil
import uuid
import unicodedata
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "dataset_cleaned.csv"
INDEX_DIR = BASE_DIR / "index"
MODEL_NAME = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
# Pinned upstream revision; override only after validating a deliberate model upgrade.
MODEL_REVISION = os.getenv(
    "EMBEDDING_MODEL_REVISION",
    "0b6dc4ef7c29dba0d2e99a5db0c855c3102310d8",
)
BATCH_SIZE = max(1, int(os.getenv("EMBEDDING_BATCH_SIZE", "32")))
CHUNK_CHARS = max(300, int(os.getenv("RAG_CHUNK_CHARS", "1200")))
CHUNK_OVERLAP = max(0, min(int(os.getenv("RAG_CHUNK_OVERLAP", "150")), CHUNK_CHARS // 2))
REQUIRED_COLUMNS = ["Jurisdictional Reference", "Type", "Description"]
OPTIONAL_METADATA_COLUMNS = [
    "Act", "Jurisdiction", "Source", "Source URL", "Effective Date",
    "Last Verified", "Status", "Year",
]


def normalize_text(value) -> str:
    if pd.isna(value):
        return ""
    value = unicodedata.normalize("NFKC", str(value))
    return re.sub(r"\s+", " ", value).strip()


def split_description(text: str) -> list[str]:
    """Split long descriptions into overlapping character windows without dropping text."""
    text = normalize_text(text)
    if len(text) <= CHUNK_CHARS:
        return [text] if text else []
    chunks, start = [], 0
    while start < len(text):
        end = min(len(text), start + CHUNK_CHARS)
        if end < len(text):
            # Prefer a sentence/word boundary in the latter half of the window.
            boundary = max(text.rfind(". ", start + CHUNK_CHARS // 2, end),
                           text.rfind("; ", start + CHUNK_CHARS // 2, end),
                           text.rfind(" ", start + CHUNK_CHARS // 2, end))
            if boundary > start:
                end = boundary + 1
        chunks.append(text[start:end].strip())
        if end >= len(text):
            break
        start = max(start + 1, end - CHUNK_OVERLAP)
    return [chunk for chunk in chunks if chunk]


def build_documents(df: pd.DataFrame) -> list[dict]:
    documents = []
    for row_number, row in df.iterrows():
        reference = row["Jurisdictional Reference"]
        category = row["Type"]
        description = row["Description"]
        chunks = split_description(description)
        for chunk_number, chunk in enumerate(chunks, start=1):
            searchable_text = (
                f"Legal reference: {reference}\n"
                f"Category: {category}\n"
                f"Description: {chunk}"
            )
            record = {
                "id": len(documents),
                "source_row": int(row_number),
                "chunk_number": chunk_number,
                "chunk_count": len(chunks),
                "reference": reference,
                "category": category,
                "description": chunk,
                "text": searchable_text,
            }
            for column in OPTIONAL_METADATA_COLUMNS:
                if column in df.columns and normalize_text(row[column]):
                    record[column.lower().replace(" ", "_")] = normalize_text(row[column])
            documents.append(record)
    return documents


def main():
    import faiss
    import numpy as np
    from sentence_transformers import SentenceTransformer

    if not DATA_FILE.exists():
        raise FileNotFoundError(f"Cleaned dataset not found: {DATA_FILE}. Run Cleaned_data.py first.")
    df = pd.read_csv(DATA_FILE, low_memory=False)
    df.columns = [normalize_text(column) for column in df.columns]
    missing = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(f"Required columns missing: {missing}. Available: {df.columns.tolist()}")

    for column in REQUIRED_COLUMNS:
        df[column] = df[column].map(normalize_text)
    df = df[df["Jurisdictional Reference"].ne("") & df["Description"].ne("")].copy()
    # Preserve different legal references even when their descriptions are identical.
    df = df.drop_duplicates(subset=REQUIRED_COLUMNS).reset_index(drop=True)
    if df.empty:
        raise ValueError("No usable legal records remain after cleaning.")

    documents = build_documents(df)
    texts = [item["text"] for item in documents]
    print(f"Loading pinned embedding model: {MODEL_NAME}@{MODEL_REVISION}")
    model = SentenceTransformer(MODEL_NAME, revision=MODEL_REVISION)
    embeddings = model.encode(
        texts, batch_size=BATCH_SIZE, show_progress_bar=True,
        normalize_embeddings=True, convert_to_numpy=True,
    )
    embeddings = np.asarray(embeddings, dtype=np.float32)
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)

    staging = INDEX_DIR.parent / f"index.staging-{uuid.uuid4().hex}"
    backup = INDEX_DIR.parent / f"index.backup-{uuid.uuid4().hex}"
    staging.mkdir(parents=True, exist_ok=False)
    try:
        faiss.write_index(index, str(staging / "legal.faiss"))
        with (staging / "metadata.json").open("w", encoding="utf-8") as handle:
            json.dump(documents, handle, ensure_ascii=False, indent=2)
        config = {
            "embedding_model": MODEL_NAME,
            "embedding_model_revision": MODEL_REVISION,
            "record_count": len(documents),
            "source_record_count": len(df),
            "embedding_dimension": int(embeddings.shape[1]),
            "source_file": DATA_FILE.name,
            "similarity_metric": "cosine_via_normalized_inner_product",
            "chunk_chars": CHUNK_CHARS,
            "chunk_overlap": CHUNK_OVERLAP,
            "batch_size": BATCH_SIZE,
            "schema_version": 3,
        }
        with (staging / "index_config.json").open("w", encoding="utf-8") as handle:
            json.dump(config, handle, ensure_ascii=False, indent=2)
        # Verify all three artifacts before touching the active index.
        saved = faiss.read_index(str(staging / "legal.faiss"))
        with (staging / "metadata.json").open(encoding="utf-8") as handle:
            saved_metadata = json.load(handle)
        with (staging / "index_config.json").open(encoding="utf-8") as handle:
            saved_config = json.load(handle)
        if saved.ntotal != len(saved_metadata) or saved.ntotal != saved_config["record_count"]:
            raise RuntimeError("Staged index/metadata/config verification failed.")

        if INDEX_DIR.exists():
            INDEX_DIR.replace(backup)
        try:
            staging.replace(INDEX_DIR)
        except Exception:
            if backup.exists() and not INDEX_DIR.exists():
                backup.replace(INDEX_DIR)
            raise
        if backup.exists():
            shutil.rmtree(backup)
        print(f"Index built: {saved.ntotal} chunks from {len(df)} source records.")
    finally:
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)
        # A backup is retained if replacement failed and active index is absent.
        if backup.exists() and INDEX_DIR.exists():
            shutil.rmtree(backup, ignore_errors=True)


if __name__ == "__main__":
    main()
