# LegalGPT demo walkthrough (2–3 minutes)

Record only after testing the application with your own dataset and Ollama model. Do not display confidential legal records, environment files, browser cookies, or database contents.

1. **Introduction (0:00–0:20)** — Explain that LegalGPT searches a supplied legal-record dataset and uses a locally hosted Ollama model. State clearly that it is an educational legal-information tool, not legal advice.
2. **Health and interface (0:20–0:40)** — Open the local application and show that the service is ready. If Ollama is unavailable, resolve that before recording.
3. **Grounded question (0:40–1:15)** — Ask a question that is directly answerable from the supplied dataset. Show the answer and retrieved legal references. Confirm that each displayed reference exists in the dataset.
4. **Follow-up (1:15–1:35)** — Ask a short follow-up that depends on the previous question. Explain that recent conversation context is used to interpret it.
5. **Attachment (1:35–2:00)** — Upload a non-confidential sample PDF or DOCX and ask for a summary. Point out that extracted attachment text is treated as untrusted input and may be incomplete.
6. **Limitations and close (2:00–2:30)** — Explain the dataset freshness limitation, local SQLite storage, browser-cookie session separation, and the fact that cookie separation is not account authentication. Remind viewers to verify current law with official sources and a qualified lawyer.

Use only verified behavior from the actual run. Do not claim benchmark accuracy, legal correctness, authentication, or complete protection from prompt injection unless independently tested and implemented.
