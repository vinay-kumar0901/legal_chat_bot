import json
import shutil
import uuid
from pathlib import Path

import faiss
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "dataset_cleaned.csv"
INDEX_DIR = BASE_DIR / "index"
INDEX_FILE = INDEX_DIR / "legal.faiss"
METADATA_FILE = INDEX_DIR / "metadata.json"
CONFIG_FILE = INDEX_DIR / "index_config.json"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
REQUIRED_COLUMNS = ["Jurisdictional Reference", "Type", "Description"]


def main():
    INDEX_DIR.parent.mkdir(parents=True, exist_ok=True)

    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"Cleaned dataset not found: {DATA_FILE}\n"
            "Run Cleaned_data.py first, or run chatbot.py to execute the full pipeline."
        )

    df = pd.read_csv(DATA_FILE, low_memory=False)
    df.columns = [str(column).strip() for column in df.columns]

    missing_columns = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing_columns:
        raise ValueError(
            f"Required columns missing: {missing_columns}\n"
            f"Available columns: {df.columns.tolist()}"
        )

    # Convert required fields to strings and trim whitespace.
    for column in REQUIRED_COLUMNS:
        df[column] = df[column].fillna("").astype(str).str.strip()

    # A usable record needs a reference and a description.
    df = df[
        df["Jurisdictional Reference"].ne("")
        & df["Description"].ne("")
    ].copy()

    # Remove duplicate legal records based on the fields used for retrieval.
    df = df.drop_duplicates(subset=REQUIRED_COLUMNS).reset_index(drop=True)

    if df.empty:
        raise ValueError("No usable legal records remain after cleaning.")

    documents = []
    for row_number, row in df.iterrows():
        reference = row["Jurisdictional Reference"]
        category = row["Type"]
        description = row["Description"]
        searchable_text = (
            f"Legal reference: {reference}\n"
            f"Category: {category}\n"
            f"Description: {description}"
        )
        documents.append({
            "id": int(row_number),
            "reference": reference,
            "category": category,
            "description": description,
            "text": searchable_text,
        })

    texts = [document["text"] for document in documents]

    print(f"Loading embedding model: {MODEL_NAME}")
    model = SentenceTransformer(MODEL_NAME)

    embeddings = model.encode(
        texts,
        batch_size=32,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )
    embeddings = np.asarray(embeddings, dtype=np.float32)

    # Inner product on normalized embeddings equals cosine similarity.
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)

    # Build a complete staged directory so index and metadata stay in sync.
    staging_dir = INDEX_DIR.parent / f"index.staging-{uuid.uuid4().hex}"
    backup_dir = INDEX_DIR.parent / f"index.backup-{uuid.uuid4().hex}"
    staging_dir.mkdir(parents=True, exist_ok=False)
    temp_index = staging_dir / "legal.faiss"
    temp_metadata = staging_dir / "metadata.json"
    temp_config = staging_dir / "index_config.json"

    faiss.write_index(index, str(temp_index))
    with temp_metadata.open("w", encoding="utf-8") as file:
        json.dump(documents, file, ensure_ascii=False, indent=2)

    config = {
        "embedding_model": MODEL_NAME,
        "record_count": len(documents),
        "embedding_dimension": int(embeddings.shape[1]),
        "source_file": DATA_FILE.name,
        "similarity_metric": "cosine_via_normalized_inner_product",
        "schema_version": 2,
    }
    with temp_config.open("w", encoding="utf-8") as file:
        json.dump(config, file, ensure_ascii=False, indent=2)

    # Verify the staged artifact set before replacing the active index.
    saved_index = faiss.read_index(str(temp_index))
    if saved_index.ntotal != len(documents):
        raise RuntimeError(
            f"Index verification failed: expected {len(documents)} records, "
            f"found {saved_index.ntotal}."
        )

    if INDEX_DIR.exists():
        INDEX_DIR.replace(backup_dir)
    try:
        staging_dir.replace(INDEX_DIR)
    except Exception:
        if backup_dir.exists() and not INDEX_DIR.exists():
            backup_dir.replace(INDEX_DIR)
        raise
    if backup_dir.exists():
        shutil.rmtree(backup_dir, ignore_errors=True)

    print("\nRAG index built successfully.")
    print(f"Indexed records: {saved_index.ntotal}")
    print(f"Index file: {INDEX_FILE / 'legal.faiss'}")
    print(f"Metadata file: {INDEX_DIR / 'metadata.json'}")
    print(f"Configuration file: {INDEX_DIR / 'index_config.json'}")


if __name__ == "__main__":
    main()
