import sys
from pathlib import Path
from types import ModuleType

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if "chromadb" not in sys.modules:
    chroma = ModuleType("chromadb")
    chroma.PersistentClient = lambda **kwargs: None
    sys.modules["chromadb"] = chroma
if "sentence_transformers" not in sys.modules:
    st = ModuleType("sentence_transformers")
    st.SentenceTransformer = lambda *args, **kwargs: None
    sys.modules["sentence_transformers"] = st

from fastapi.testclient import TestClient
import app


def test_home_and_validation():
    with TestClient(app.app) as client:
        response = client.get("/")
        assert response.status_code == 200
        assert response.json()["status"] == "ok"
        response = client.post("/api/v1/videos", json={"url": "https://example.com/not-youtube"})
        assert response.status_code == 422


def test_query_missing_video_returns_404(monkeypatch):
    monkeypatch.setattr(app, "get_video", lambda video_id: None)
    with TestClient(app.app) as client:
        response = client.post("/api/v1/query", json={"query": "What is this?", "video_id": "dQw4w9WgXcQ"})
        assert response.status_code == 404


def test_compare_rejects_duplicate_video_ids():
    with TestClient(app.app) as client:
        response = client.post("/api/v1/compare", json={
            "topic": "RAG",
            "video_ids": ["dQw4w9WgXcQ", "dQw4w9WgXcQ"],
        })
        assert response.status_code == 422


def test_optional_api_key_protection(monkeypatch):
    monkeypatch.setattr(app, "API_KEY", "secret")
    with TestClient(app.app) as client:
        response = client.get("/metrics")
        assert response.status_code == 401
        response = client.get("/metrics", headers={"X-API-Key": "secret"})
        assert response.status_code == 200


def test_legacy_youtube_spelling_and_alias(monkeypatch):
    monkeypatch.setattr(app, "fetch_transcript", lambda url: {"segments": []})
    monkeypatch.setattr(app, "ingest_transcript", lambda transcript: {"chunk_count": 2})
    monkeypatch.setattr(app, "upsert_video", lambda *args, **kwargs: None)
    with TestClient(app.app) as client:
        for path in ("/youtube_url", "/yourube_url"):
            response = client.post(path, json={"url": "https://www.youtube.com/watch?v=dQw4w9WgXcQ"})
            assert response.status_code == 200
            assert response.json()["chunk_count"] == 2
