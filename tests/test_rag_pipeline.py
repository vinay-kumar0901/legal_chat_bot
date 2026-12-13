import pandas as pd

from build_index import build_documents, split_description
from search_rag import _BM25
from evaluate_rag import normalize_reference


def test_long_description_is_chunked_with_overlap():
    text = " ".join(f"legal sentence number {i}." for i in range(200))
    chunks = split_description(text)
    assert len(chunks) > 1
    assert all(chunks)
    assert chunks[1][:80] in chunks[0]


def test_build_documents_preserves_reference_and_source_row():
    frame = pd.DataFrame([{
        "Jurisdictional Reference": "RTE Act Section 17",
        "Type": "Education",
        "Description": "No child shall be subjected to physical punishment.",
        "Jurisdiction": "India",
    }])
    docs = build_documents(frame)
    assert docs[0]["reference"] == "RTE Act Section 17"
    assert docs[0]["source_row"] == 0
    assert docs[0]["jurisdiction"] == "India"


def test_bm25_lexical_search_ranks_exact_legal_terms():
    bm25 = _BM25([
        ["right", "to", "education", "section", "3"],
        ["physical", "punishment", "section", "17"],
        ["admission", "age", "proof", "section", "14"],
    ])
    scores = bm25.scores("physical punishment at school")
    assert scores[1] > scores[0]
    assert scores[1] > scores[2]


def test_reference_normalization_does_not_merge_distinct_sections():
    assert normalize_reference("The RTE Act, Section no. 17") == normalize_reference("RTE Act section 17")
    assert normalize_reference("RTE Act Section 17") != normalize_reference("RTE Act Section 18")
