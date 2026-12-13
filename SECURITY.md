# Security notes

Please do not report secrets, private legal documents, or personal data in public issues.

## Current protections
- HMAC-signed HttpOnly browser session cookie.
- Same-origin request check when an Origin header is present.
- Bounded question/file/upload/extracted-text sizes.
- Generic health/error responses.
- SQLite foreign keys and message completion states.
- Attachment text is handled as untrusted prompt data.

## Important limitations
The cookie is session isolation, not user authentication. The application is intended for local or controlled development use. Before public deployment, add real authentication and authorization, HTTPS, deployment-level rate limiting, CSRF controls, secure secret storage, backup/retention controls, and a privacy/legal review.

Never commit `.env`, API tokens, SQLite databases, uploaded files, or confidential evaluation datasets.
