import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
CHROMA_PATH = os.getenv("CHROMA_PATH", str(BASE_DIR / "chroma_db"))
SQLITE_PATH = os.getenv("SQLITE_PATH", str(BASE_DIR / "tube_ai.sqlite3"))
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
DEFAULT_LANGUAGES = [x.strip() for x in os.getenv("TRANSCRIPT_LANGUAGES", "en,hi").split(",") if x.strip()]
CHUNK_SIZE = max(200, int(os.getenv("CHUNK_SIZE", "1200")))
CHUNK_OVERLAP_SEGMENTS = max(0, int(os.getenv("CHUNK_OVERLAP_SEGMENTS", "1")))
RETRIEVAL_K = max(3, int(os.getenv("RETRIEVAL_K", "12")))
FINAL_CONTEXT_K = max(1, min(int(os.getenv("FINAL_CONTEXT_K", "5")), RETRIEVAL_K))
MAX_CONTEXT_CHARS = max(1000, int(os.getenv("MAX_CONTEXT_CHARS", "12000")))
RETRIEVAL_THRESHOLD = min(1.0, max(0.0, float(os.getenv("RETRIEVAL_THRESHOLD", "0.30"))))
MAX_CONVERSATION_MESSAGES = max(2, int(os.getenv("MAX_CONVERSATION_MESSAGES", "8")))
API_KEY = os.getenv("TUBE_AI_API_KEY", "").strip()
CORS_ORIGINS = [x.strip() for x in os.getenv("CORS_ORIGINS", "*").split(",") if x.strip()]
