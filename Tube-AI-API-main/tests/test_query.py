import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# The execution environment used for unit tests may not have heavy vector packages installed.
# Stub only the imports needed to exercise the deterministic ranking logic.
if "chromadb" not in sys.modules:
    chroma = ModuleType("chromadb")
    chroma.PersistentClient = lambda **kwargs: None
    sys.modules["chromadb"] = chroma
if "sentence_transformers" not in sys.modules:
    st = ModuleType("sentence_transformers")
    st.SentenceTransformer = lambda *args, **kwargs: None
    sys.modules["sentence_transformers"] = st

from services import query


class FakeModel:
    def encode(self, text, normalize_embeddings=True):
        return [1.0, 0.0]


class FakeCollection:
    def count(self):
        return 3

    def query(self, **kwargs):
        return {
            "documents": [[
                "RAG retrieves relevant context from a vector database.",
                "This video discusses cooking recipes and ingredients.",
                "Embeddings represent text as vectors for similarity search.",
            ]],
            "metadatas": [[
                {"start_time": 10, "end_time": 20, "chunk_number": 0},
                {"start_time": 30, "end_time": 40, "chunk_number": 1},
                {"start_time": 50, "end_time": 60, "chunk_number": 2},
            ]],
            "distances": [[0.05, 0.95, 0.25]],
        }


def test_query_ranks_relevant_evidence(monkeypatch):
    monkeypatch.setattr(query, "get_collection", lambda video_id: FakeCollection())
    monkeypatch.setattr(query, "get_embedding_model", lambda: FakeModel())
    result = query.user_query("What is RAG and embeddings?", "dQw4w9WgXcQ")
    assert result["sources"]
    assert result["sources"][0]["metadata"]["chunk_number"] == 0
    assert result["retrieval_confidence"] > 0.5
    assert "00:10-00:20" in result["context"]


def test_timestamp_formatting():
    assert query.format_timestamp(0) == "00:00"
    assert query.format_timestamp(65) == "01:05"
    assert query.format_timestamp(3661) == "1:01:01"
