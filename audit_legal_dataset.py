"""Create a review report for possible legal-dataset quality issues; never auto-correct law."""
from __future__ import annotations

import re
import unicodedata
from pathlib import Path

import pandas as pd

BASE = Path(__file__).resolve().parent
INPUT = BASE / "dataset_cleaned.csv"
OUTPUT = BASE / "dataset_quality_audit.csv"
REQUIRED = ["Jurisdictional Reference", "Type", "Description"]


def norm(value):
    value = unicodedata.normalize("NFKC", str(value or "")).lower()
    return re.sub(r"\s+", " ", value).strip()


def main():
    if not INPUT.exists():
        raise FileNotFoundError("dataset_cleaned.csv not found. Run Cleaned_data.py first.")
    df = pd.read_csv(INPUT, low_memory=False).fillna("")
    missing = [column for column in REQUIRED if column not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    for column in REQUIRED:
        df[column] = df[column].map(lambda x: str(x).strip())
    report = []
    for row_id, row in df.iterrows():
        if not row["Jurisdictional Reference"]:
            report.append({"row": row_id, "issue": "missing_reference", "reference": "",
                           "description": row["Description"][:300]})
        if not row["Description"]:
            report.append({"row": row_id, "issue": "missing_description",
                           "reference": row["Jurisdictional Reference"], "description": ""})
    duplicate_refs = df[df["Jurisdictional Reference"].duplicated(keep=False)]
    for row_id, row in duplicate_refs.iterrows():
        report.append({"row": row_id, "issue": "repeated_reference_review",
                       "reference": row["Jurisdictional Reference"], "description": row["Description"][:300]})
    df["_description_norm"] = df["Description"].map(norm)
    repeated_descriptions = df[df["_description_norm"].duplicated(keep=False) & df["_description_norm"].ne("")]
    for row_id, row in repeated_descriptions.iterrows():
        report.append({"row": row_id, "issue": "same_description_multiple_records_review",
                       "reference": row["Jurisdictional Reference"], "description": row["Description"][:300]})
    pd.DataFrame(report, columns=["row", "issue", "reference", "description"]).to_csv(
        OUTPUT, index=False, encoding="utf-8"
    )
    print(f"Audit complete. {len(report)} review flags written to {OUTPUT}.")
    print("Flags are candidates for human legal-data review, not proof of incorrect law.")


if __name__ == "__main__":
    main()
