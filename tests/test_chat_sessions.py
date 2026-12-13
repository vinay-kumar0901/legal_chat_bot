from fastapi.testclient import TestClient

import app as legal_app


def test_chat_history_is_scoped_to_browser_cookie(tmp_path, monkeypatch):
    monkeypatch.setattr(legal_app, "DB_PATH", tmp_path / "test.sqlite3")
    legal_app.init_db()

    with TestClient(legal_app.app) as first:
        created = first.post("/api/chats", json={"title": "First browser"})
        assert created.status_code == 200
        chat_id = created.json()["id"]
        assert len(first.get("/api/chats").json()) == 1

    with TestClient(legal_app.app) as second:
        assert second.get("/api/chats").status_code == 200
        assert second.get("/api/chats").json() == []
        assert second.get(f"/api/chats/{chat_id}/messages").status_code == 404


def test_chat_title_validation(tmp_path, monkeypatch):
    monkeypatch.setattr(legal_app, "DB_PATH", tmp_path / "test.sqlite3")
    legal_app.init_db()
    with TestClient(legal_app.app) as client:
        response = client.post("/api/chats", json={"title": "x" * 100})
        assert response.status_code == 422
