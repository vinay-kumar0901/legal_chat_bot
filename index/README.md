# Generated RAG index

This directory intentionally does not include the old pre-chunking FAISS index. Rebuild it from the included dataset and pinned model revision:

```bash
python Cleaned_data.py
python build_index.py
```

The builder writes `legal.faiss`, `metadata.json`, and `index_config.json` together after verifying the staged index. Do not commit stale index artifacts after changing the embedding model or chunking configuration.
