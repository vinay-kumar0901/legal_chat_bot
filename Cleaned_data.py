"""Normalize the source CSV without merging distinct legal references."""
from __future__ import annotations

import unicodedata
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
INPUT_FILE = BASE_DIR / "dataset.csv"
OUTPUT_FILE = BASE_DIR / "dataset_cleaned.csv"
REQUIRED_COLUMNS = ["Jurisdictional Reference", "Type", "Description"]


def clean_value(value):
    if pd.isna(value):
        return ""
    return " ".join(unicodedata.normalize("NFKC", str(value)).split())


def main():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"Original dataset not found: {INPUT_FILE}")
    df = pd.read_csv(INPUT_FILE, low_memory=False)
    df.columns = [clean_value(column) for column in df.columns]
    missing = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(f"Required columns missing: {missing}. Available: {df.columns.tolist()}")
    for column in df.columns:
        df[column] = df[column].map(clean_value)
    before = len(df)
    # Full-row deduplication only. Different section references must remain distinct.
    df = df.drop_duplicates(keep="first").reset_index(drop=True)
    df.to_csv(OUTPUT_FILE, index=False, encoding="utf-8")
    print(f"Rows read: {before}; exact duplicate rows removed: {before - len(df)}")
    print(f"Cleaned dataset: {OUTPUT_FILE} ({len(df)} rows)")


if __name__ == "__main__":
    main()
