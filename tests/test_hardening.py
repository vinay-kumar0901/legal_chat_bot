from fastapi.testclient import TestClient

import app as legal_app
from evaluate_rag import normalize_reference


def test_health_does_not_disclose_internal_error(monkeypatch):
    monkeypatch.setattr(legal_app, "_runtime", None)
    with TestClient(legal_app.app) as client:
        payload = client.get("/healthz").json()
    assert payload["status"] == "degraded"
    assert "detail" not in payload
    assert "exception" not in str(payload).lower()


def test_session_cookie_is_signed_and_tampering_rejected():
    session_id = "a" * 64
    signed = legal_app._sign_session(session_id)
    assert legal_app._valid_session(signed) == session_id
    assert legal_app._valid_session(session_id + "." + "0" * 64) is None
    assert legal_app._valid_session(session_id) is None


def test_database_migrates_message_status_column(tmp_path, monkeypatch):
    monkeypatch.setattr(legal_app, "DB_PATH", tmp_path / "migration.sqlite3")
    legal_app.init_db()
    with legal_app.connect() as db:
        columns = {row["name"] for row in db.execute("PRAGMA table_info(messages)")}
    assert "status" in columns
    assert "attachments" in columns


def test_question_length_limit_is_enforced(tmp_path, monkeypatch):
    monkeypatch.setattr(legal_app, "DB_PATH", tmp_path / "limits.sqlite3")
    legal_app.init_db()
    with TestClient(legal_app.app) as client:
        chat_id = client.post("/api/chats", json={"title": "Limit test"}).json()["id"]
        response = client.post(
            f"/api/chats/{chat_id}/ask",
            data={"question": "x" * (legal_app.MAX_QUESTION_CHARS + 1)},
        )
    assert response.status_code == 413


def test_reference_normalization_handles_formatting_only():
    assert normalize_reference("The Right to Education Act, Section no. 17") == \
           normalize_reference("Right to Education Act section 17")
    # The normalizer must not infer that different section numbers are equivalent.
    assert normalize_reference("RTE Act Section 17") != normalize_reference("RTE Act Section 18")


def test_colab_proxy_origin_is_allowed_when_explicitly_enabled(monkeypatch, tmp_path):
    monkeypatch.setattr(legal_app, "DB_PATH", tmp_path / "colab-origin.sqlite3")
    monkeypatch.setattr(legal_app, "ALLOW_COLAB_PROXY", True)
    legal_app.init_db()
    with TestClient(legal_app.app) as client:
        response = client.post(
            "/api/chats",
            json={"title": "Colab proxy request"},
            headers={"Origin": "https://8000-example.asia-southeast1.prod.r.colab.dev"},
        )
    assert response.status_code == 200
    assert response.json()["id"]


def test_untrusted_cross_origin_is_still_blocked(monkeypatch, tmp_path):
    monkeypatch.setattr(legal_app, "DB_PATH", tmp_path / "blocked-origin.sqlite3")
    monkeypatch.setattr(legal_app, "ALLOW_COLAB_PROXY", True)
    legal_app.init_db()
    with TestClient(legal_app.app) as client:
        response = client.post(
            "/api/chats",
            json={"title": "Should be blocked"},
            headers={"Origin": "https://attacker.example"},
        )
    assert response.status_code == 403
