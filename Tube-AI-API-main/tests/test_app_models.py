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

from app import CompareRequest, UserQuery, UserURL
from pydantic import ValidationError


def test_request_models_validate():
    assert UserURL(url="https://youtu.be/dQw4w9WgXcQ").url.startswith("https://")
    assert UserQuery(query="What is RAG?", video_id="dQw4w9WgXcQ")
    assert len(CompareRequest(topic="RAG", video_ids=["dQw4w9WgXcQ", "9bZkp7q19f0"]).video_ids) == 2


def test_request_models_reject_bad_values():
    for value in ["", "abc", "https://example.com/foo"]:
        try:
            UserURL(url=value)
            assert False, value
        except ValidationError:
            pass
    try:
        CompareRequest(topic="RAG", video_ids=["dQw4w9WgXcQ", "dQw4w9WgXcQ"])
        assert False
    except ValidationError:
        pass
