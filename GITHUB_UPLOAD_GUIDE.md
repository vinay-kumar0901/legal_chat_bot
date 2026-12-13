# GitHub upload guide (beginner steps)

This project ZIP is structured for the repository workflow at `.github/workflows/replace-from-zip.yml`.

## Before uploading
1. Extract the downloaded ZIP on your computer.
2. Confirm the extracted folder is named `legal_chat_bot-main`.
3. Open it and confirm `app.py`, `chatbot.py`, `search_rag.py`, `static/index.html`, and `.github/workflows/ci.yml` exist.
4. Do not add `.env`, Hugging Face tokens, API keys, SQLite databases, uploads, or private evaluation data.

## Create the ZIP expected by the workflow
Create a ZIP file named exactly:

`LegalGPT_GitHub_Updated.zip`

The ZIP must contain the folder `legal_chat_bot-main` at its root, not just the files directly. Expected layout:

```text
LegalGPT_GitHub_Updated.zip
└── legal_chat_bot-main/
    ├── app.py
    ├── chatbot.py
    ├── search_rag.py
    ├── static/
    └── .github/workflows/ci.yml
```

## Upload and run the workflow
1. Open `https://github.com/vinay-kumar0901/legal_chat_bot`.
2. Select **Add file → Upload files**.
3. Upload `LegalGPT_GitHub_Updated.zip` to the repository root.
4. Commit that upload to `main`.
5. Open **Actions**.
6. Select **Replace repository from updated ZIP**.
7. Click **Run workflow**, select `main`, and confirm.
8. Open the run and expand every step. Confirm extraction, rsync replacement, and commit/push succeeded.
9. The workflow deletes the uploaded ZIP from the repository after extracting it.
10. Open the repository and verify the new files and commit.
11. Open **Actions → LegalGPT CI** and confirm the test-and-lint workflow passes.

## What the replacement workflow preserves
- `.github/workflows/replace-from-zip.yml` itself, so the manual workflow remains available.
- Existing Dockerfile/docker-compose files.
- Common logging modules and log files.
- It copies the new `.github/workflows/ci.yml` file.

The workflow uses `rsync --delete` for the application tree. Review the commit diff after it runs. Any custom file not included in the ZIP and not excluded by the workflow may be removed.

## After upload
The old FAISS index is intentionally not included because it was built before the updated chunking/model-revision configuration. In Google Colab or your local environment, run:

```bash
python Cleaned_data.py
python audit_legal_dataset.py
python build_index.py
```

Then create a verified `evaluation_dataset.jsonl` and run `python evaluate_rag.py`. Do not use guessed expected references.

Finally, configure `.env`/Colab Secrets, start Ollama, and test the live app. A green GitHub Actions run verifies repository automation and CI tests; it does not prove the LLM service or legal answers are correct.

## Preserve existing Docker and log files during ZIP replacement

The replacement workflow is stored in `.github/`, and that directory is intentionally excluded from the ZIP sync. Before running the workflow, update the existing `.github/workflows/replace-from-zip.yml` in GitHub so the `rsync -a --delete` command includes these exclusions:

```bash
--exclude='Dockerfile*' \
--exclude='dockerfile*' \
--exclude='docker-compose*.yml' \
--exclude='docker-compose*.yaml' \
--exclude='compose*.yml' \
--exclude='compose*.yaml' \
--exclude='logs/' \
--exclude='**/logs/**' \
--exclude='*.log' \
```

Commit that workflow edit first. Then upload `LegalGPT_GitHub_Updated.zip` and run the replacement workflow. This is necessary because the running workflow does not replace files inside `.github/`.
