import requests
from fastapi.testclient import TestClient

import app as app_module
from conftest import make_chunk

client = TestClient(app_module.app)


def test_validation_rejects_bad_requests():
    assert client.post("/search", json={"question": "hi"}).status_code == 422          # too short
    assert client.post("/search", json={"question": "valid question", "k": 500}).status_code == 422
    assert client.post("/search", json={"question": "valid question", "mode": "magic"}).status_code == 422


def test_search_endpoint(monkeypatch, fake_connect):
    monkeypatch.setattr(app_module.psycopg, "connect", fake_connect)
    monkeypatch.setattr(app_module, "search", lambda conn, q, k, mode: [make_chunk(7, page=3)])
    response = client.post("/search", json={"question": "what is validation?"})
    assert response.status_code == 200
    assert response.json()["sources"][0]["id"] == 7


def test_requirements_endpoint_404_when_section_missing(monkeypatch, fake_connect):
    monkeypatch.setattr(app_module.psycopg, "connect", fake_connect)
    monkeypatch.setattr(app_module, "section_chunks", lambda conn, section, doc: [])
    assert client.post("/requirements", json={"section": "Article 999"}).status_code == 404


def test_ollama_down_returns_503(monkeypatch):
    def broken_agent(question):
        raise requests.ConnectionError("Ollama is not running")
    monkeypatch.setattr(app_module, "run_agent", broken_agent)
    response = client.post("/agent", json={"question": "valid question"})
    assert response.status_code == 503
    assert "unavailable" in response.json()["detail"]


def test_web_ui_is_served_at_root():
    response = client.get("/")
    assert response.status_code == 200
    assert "SafetyDocs RAG" in response.text
    # API routes still win over the static mount registered after them
    assert client.get("/docs").status_code == 200
