import sqlite3

from fastapi.testclient import TestClient

import api
import backend
import db
from ai import AIServiceError


def test_health_endpoint():
    with TestClient(api.app) as client:
        response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_complaint_endpoint_validates_and_saves(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DEFAULT_DATABASE_PATH", tmp_path / "api.sqlite")

    with TestClient(api.app) as client:
        invalid_response = client.post(
            "/complaints",
            json={"category": "   ", "description": "Details"},
        )
        response = client.post(
            "/complaints",
            json={"category": "Library", "description": "A chair is damaged."},
        )

    assert invalid_response.status_code == 422
    assert response.status_code == 201
    assert response.json()["success"] is True
    assert response.json()["complaint_id"] == 1


def test_chat_endpoint_uses_backend_and_returns_sources(monkeypatch, tmp_path):
    monkeypatch.setattr(db, "DEFAULT_DATABASE_PATH", tmp_path / "api.sqlite")
    monkeypatch.setattr(
        backend,
        "ask_question",
        lambda session_key, message: backend.ChatResult(
            answer="Return books on time.",
            sources=["library_rules.txt"],
        ),
    )

    with TestClient(api.app) as client:
        response = client.post(
            "/chat",
            json={
                "session_key": "demo-session",
                "message": "How do I return library books?",
            },
        )

    assert response.status_code == 200
    assert response.json() == {
        "answer": "Return books on time.",
        "sources": ["library_rules.txt"],
    }


def test_chat_endpoint_returns_422_for_invalid_request():
    with TestClient(api.app) as client:
        blank_response = client.post(
            "/chat",
            json={"session_key": "demo-session", "message": "   "},
        )
        extra_response = client.post(
            "/chat",
            json={
                "session_key": "demo-session",
                "message": "Library rules",
                "unexpected": "value",
            },
        )

    assert blank_response.status_code == 422
    assert extra_response.status_code == 422


def test_chat_endpoint_returns_503_for_ai_failure(monkeypatch):
    def fail_ai_request(*_args, **_kwargs):
        raise AIServiceError("Gemini is unavailable.")

    monkeypatch.setattr(backend, "ask_question", fail_ai_request)

    with TestClient(api.app) as client:
        response = client.post(
            "/chat",
            json={
                "session_key": "demo-session",
                "message": "What are the library rules?",
            },
        )

    assert response.status_code == 503
    assert "Gemini" in response.json()["detail"]


def test_complaint_endpoint_returns_500_for_database_failure(monkeypatch):
    def fail_database_request(*_args, **_kwargs):
        raise sqlite3.OperationalError("database unavailable")

    monkeypatch.setattr(backend, "register_complaint", fail_database_request)

    with TestClient(api.app) as client:
        response = client.post(
            "/complaints",
            json={
                "category": "Library",
                "description": "A chair is damaged.",
            },
        )

    assert response.status_code == 500
    assert response.json()["detail"] == (
        "The complaint could not be saved. Please try again later."
    )
