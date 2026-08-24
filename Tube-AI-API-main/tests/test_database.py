import importlib
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def load_db(tmp_path, monkeypatch):
    monkeypatch.setenv("SQLITE_PATH", str(tmp_path / "test.sqlite3"))
    import config
    import database
    importlib.reload(config)
    importlib.reload(database)
    database.init_db()
    return database


def test_job_lifecycle_and_video_upsert(tmp_path, monkeypatch):
    db = load_db(tmp_path, monkeypatch)
    db.upsert_video("dQw4w9WgXcQ", "https://youtu.be/dQw4w9WgXcQ", status="PROCESSING")
    db.create_job("job-1", "dQw4w9WgXcQ")
    db.update_job("job-1", "PROCESSING")
    job = db.get_job("job-1")
    assert job["status"] == "PROCESSING"
    db.update_job("job-1", "COMPLETED")
    assert db.get_job("job-1")["status"] == "COMPLETED"


def test_conversation_cannot_switch_videos(tmp_path, monkeypatch):
    db = load_db(tmp_path, monkeypatch)
    db.upsert_video("dQw4w9WgXcQ", "https://youtu.be/dQw4w9WgXcQ", status="READY")
    db.upsert_video("9bZkp7q19f0", "https://youtu.be/9bZkp7q19f0", status="READY")
    db.create_conversation("conversation-1", "dQw4w9WgXcQ")
    with pytest.raises(ValueError):
        db.create_conversation("conversation-1", "9bZkp7q19f0")


def test_messages_and_limits(tmp_path, monkeypatch):
    db = load_db(tmp_path, monkeypatch)
    db.upsert_video("dQw4w9WgXcQ", "https://youtu.be/dQw4w9WgXcQ", status="READY")
    db.create_conversation("conversation-2", "dQw4w9WgXcQ")
    db.add_message("conversation-2", "user", "What is RAG?")
    db.add_message("conversation-2", "assistant", "It retrieves relevant context before generation.")
    messages = db.get_messages("conversation-2", limit=1)
    assert len(messages) == 1
    assert messages[0]["role"] == "assistant"


def test_only_one_active_job_per_video(tmp_path, monkeypatch):
    db = load_db(tmp_path, monkeypatch)
    db.upsert_video("dQw4w9WgXcQ", "https://youtu.be/dQw4w9WgXcQ", status="PROCESSING")
    db.create_job("job-active-1", "dQw4w9WgXcQ")
    with pytest.raises(Exception):
        db.create_job("job-active-2", "dQw4w9WgXcQ")
