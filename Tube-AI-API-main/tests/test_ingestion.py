import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if "chromadb" not in sys.modules:
    chroma = ModuleType("chromadb")
    chroma.PersistentClient = lambda **kwargs: None
    sys.modules["chromadb"] = chroma
if "sentence_transformers" not in sys.modules:
    st = ModuleType("sentence_transformers")
    st.SentenceTransformer = lambda *args, **kwargs: None
    sys.modules["sentence_transformers"] = st

from services import embedding
from services import chunk_extractor


def test_ingestion_is_idempotent(monkeypatch):
    calls = []

    class FakeCollection:
        def upsert(self, **kwargs):
            calls.append(kwargs)

    class FakeClient:
        def get_or_create_collection(self, **kwargs):
            assert kwargs["metadata"]["hnsw:space"] == "cosine"
            return FakeCollection()

    class FakeModel:
        def encode(self, documents, normalize_embeddings=True):
            return [[1.0, 0.0] for _ in documents]

    monkeypatch.setattr(embedding, "get_chroma_client", lambda: FakeClient())
    monkeypatch.setattr(embedding, "get_embedding_model", lambda: FakeModel())
    transcript = {
        "video_id": "dQw4w9WgXcQ",
        "language_code": "en",
        "segments": [
            {"text": "first segment", "start": 0, "duration": 2, "end": 2},
            {"text": "second segment", "start": 2, "duration": 2, "end": 4},
        ],
    }
    embedding.ingest_transcript(transcript)
    embedding.ingest_transcript(transcript)
    assert len(calls) == 2
    assert calls[0]["ids"] == calls[1]["ids"]
    assert calls[0]["metadatas"][0]["start_time"] == 0


def test_fetch_transcript_preserves_metadata(monkeypatch):
    class FakeTranscript:
        language = "English"
        language_code = "en"
        is_generated = False

        def __iter__(self):
            return iter([
                SimpleNamespace(text=" hello ", start=1, duration=2),
                SimpleNamespace(text="", start=3, duration=1),
            ])

    class FakeAPI:
        def fetch(self, video_id, languages):
            assert video_id == "dQw4w9WgXcQ"
            assert languages == ["en", "hi"]
            return FakeTranscript()

    fake_module = ModuleType("youtube_transcript_api")
    fake_module.YouTubeTranscriptApi = FakeAPI
    monkeypatch.setitem(sys.modules, "youtube_transcript_api", fake_module)
    result = chunk_extractor.fetch_transcript("https://youtu.be/dQw4w9WgXcQ")
    assert result["language_code"] == "en"
    assert result["segments"] == [{"text": "hello", "start": 1.0, "duration": 2.0, "end": 3.0}]
