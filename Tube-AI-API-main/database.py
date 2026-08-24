import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from config import SQLITE_PATH

VIDEO_STATUSES = {"PROCESSING", "READY", "FAILED"}
JOB_STATUSES = {"QUEUED", "PROCESSING", "COMPLETED", "FAILED"}
MESSAGE_ROLES = {"user", "assistant"}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def init_db() -> None:
    Path(SQLITE_PATH).parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(SQLITE_PATH) as conn:
        conn.execute("PRAGMA foreign_keys=ON")
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS videos (
                video_id TEXT PRIMARY KEY,
                url TEXT NOT NULL,
                language TEXT,
                language_code TEXT,
                is_generated INTEGER DEFAULT 0,
                transcript_segments INTEGER DEFAULT 0,
                chunk_count INTEGER DEFAULT 0,
                status TEXT NOT NULL DEFAULT 'PROCESSING',
                error TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS jobs (
                job_id TEXT PRIMARY KEY,
                video_id TEXT,
                status TEXT NOT NULL,
                error TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                FOREIGN KEY(video_id) REFERENCES videos(video_id) ON DELETE SET NULL
            );
            CREATE INDEX IF NOT EXISTS idx_jobs_video_status ON jobs(video_id, status);
            DELETE FROM jobs WHERE rowid NOT IN (
                SELECT MAX(rowid) FROM jobs WHERE status IN ('QUEUED', 'PROCESSING') GROUP BY video_id
            ) AND status IN ('QUEUED', 'PROCESSING') AND video_id IS NOT NULL;
            CREATE UNIQUE INDEX IF NOT EXISTS uq_active_video_job ON jobs(video_id) WHERE status IN ('QUEUED', 'PROCESSING');
            CREATE TABLE IF NOT EXISTS conversations (
                conversation_id TEXT PRIMARY KEY,
                video_id TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                FOREIGN KEY(video_id) REFERENCES videos(video_id) ON DELETE CASCADE
            );
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                conversation_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY(conversation_id) REFERENCES conversations(conversation_id) ON DELETE CASCADE
            );
            CREATE INDEX IF NOT EXISTS idx_messages_conversation_id ON messages(conversation_id, id);
            """
        )


@contextmanager
def db():
    init_db()
    conn = sqlite3.connect(SQLITE_PATH, timeout=10)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys=ON")
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def upsert_video(video_id: str, url: str, **fields) -> None:
    status = fields.pop("status", "PROCESSING")
    if status not in VIDEO_STATUSES:
        raise ValueError(f"Invalid video status: {status}")
    now = _utc_now()
    with db() as conn:
        conn.execute(
            """INSERT INTO videos(video_id,url,status,created_at,updated_at)
               VALUES(?,?,?,?,?)
               ON CONFLICT(video_id) DO UPDATE SET url=excluded.url, status=excluded.status, updated_at=excluded.updated_at""",
            (video_id, url, status, now, now),
        )
        allowed = {k: v for k, v in fields.items() if k in {
            "language", "language_code", "is_generated", "transcript_segments", "chunk_count", "error"
        }}
        if allowed:
            sets = ", ".join(f"{k}=?" for k in allowed)
            conn.execute(f"UPDATE videos SET {sets}, updated_at=? WHERE video_id=?", (*allowed.values(), now, video_id))


def get_video(video_id: str):
    with db() as conn:
        row = conn.execute("SELECT * FROM videos WHERE video_id=?", (video_id,)).fetchone()
        return dict(row) if row else None


def get_active_job(video_id: str):
    with db() as conn:
        row = conn.execute(
            "SELECT * FROM jobs WHERE video_id=? AND status IN ('QUEUED','PROCESSING') ORDER BY created_at DESC LIMIT 1",
            (video_id,),
        ).fetchone()
        return dict(row) if row else None


def create_job(job_id: str, video_id: str | None = None) -> None:
    now = _utc_now()
    with db() as conn:
        conn.execute("INSERT INTO jobs VALUES(?,?,?,?,?,?)", (job_id, video_id, "QUEUED", None, now, now))


def update_job(job_id: str, status: str, video_id: str | None = None, error: str | None = None) -> None:
    if status not in JOB_STATUSES:
        raise ValueError(f"Invalid job status: {status}")
    with db() as conn:
        conn.execute(
            "UPDATE jobs SET status=?, video_id=COALESCE(?,video_id), error=?, updated_at=? WHERE job_id=?",
            (status, video_id, error, _utc_now(), job_id),
        )


def get_job(job_id: str):
    with db() as conn:
        row = conn.execute("SELECT * FROM jobs WHERE job_id=?", (job_id,)).fetchone()
        return dict(row) if row else None


def create_conversation(conversation_id: str, video_id: str) -> None:
    now = _utc_now()
    with db() as conn:
        existing = conn.execute("SELECT video_id FROM conversations WHERE conversation_id=?", (conversation_id,)).fetchone()
        if existing and existing["video_id"] != video_id:
            raise ValueError("Conversation belongs to a different video")
        conn.execute("INSERT OR IGNORE INTO conversations VALUES(?,?,?,?)", (conversation_id, video_id, now, now))


def get_conversation(conversation_id: str):
    with db() as conn:
        row = conn.execute("SELECT * FROM conversations WHERE conversation_id=?", (conversation_id,)).fetchone()
        return dict(row) if row else None


def add_message(conversation_id: str, role: str, content: str) -> None:
    if role not in MESSAGE_ROLES:
        raise ValueError("Invalid message role")
    if not content.strip():
        raise ValueError("Message content cannot be empty")
    with db() as conn:
        if not conn.execute("SELECT 1 FROM conversations WHERE conversation_id=?", (conversation_id,)).fetchone():
            raise ValueError("Conversation not found")
        now = _utc_now()
        conn.execute("INSERT INTO messages(conversation_id,role,content,created_at) VALUES(?,?,?,?)", (conversation_id, role, content, now))
        conn.execute("UPDATE conversations SET updated_at=? WHERE conversation_id=?", (now, conversation_id))


def get_messages(conversation_id: str, limit: int = 8):
    limit = max(1, min(int(limit), 50))
    with db() as conn:
        rows = conn.execute(
            "SELECT role,content FROM messages WHERE conversation_id=? ORDER BY id DESC LIMIT ?",
            (conversation_id, limit),
        ).fetchall()
        return [dict(r) for r in reversed(rows)]
