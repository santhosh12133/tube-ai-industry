import logging
import sqlite3
import time
import uuid
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import BackgroundTasks, Depends, FastAPI, Header, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator

from config import API_KEY, CORS_ORIGINS, MAX_CONVERSATION_MESSAGES, OLLAMA_MODEL
from database import (
    add_message, create_conversation, create_job, get_active_job, get_conversation,
    get_job, get_messages, get_video, init_db, update_job, upsert_video,
)
from services.chunk_extractor import chunk_transcript, extract_video_id, fetch_transcript
from services.embedding import get_chroma_client, get_collection, ingest_transcript
from services.ollama_connection import chat, generate_summary, llama3_model, ollama_health
from services.query import user_query

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
logger = logging.getLogger("tube-ai")

@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    yield


app = FastAPI(
    title="Tube Intelligence API",
    description="Production-oriented grounded RAG API for YouTube research.",
    version="3.0.0",
    lifespan=lifespan,
)
app.add_middleware(CORSMiddleware, allow_origins=CORS_ORIGINS, allow_methods=["*"], allow_headers=["*"])
_metrics = {"requests": 0, "errors": 0, "total_latency_ms": 0.0}


@app.middleware("http")
async def request_metrics(request: Request, call_next):
    started = time.perf_counter()
    try:
        response = await call_next(request)
        if response.status_code >= 400:
            _metrics["errors"] += 1
        return response
    finally:
        _metrics["requests"] += 1
        _metrics["total_latency_ms"] += (time.perf_counter() - started) * 1000


def require_api_key(x_api_key: Optional[str] = Header(default=None)) -> None:
    if API_KEY and x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid or missing API key")


class UserURL(BaseModel):
    url: str = Field(min_length=1, max_length=500)

    @field_validator("url")
    @classmethod
    def validate_url(cls, value: str) -> str:
        extract_video_id(value)
        return value.strip()


class UserQuery(BaseModel):
    query: str = Field(min_length=2, max_length=4000)
    video_id: str = Field(pattern=r"^[A-Za-z0-9_-]{11}$")
    conversation_id: Optional[str] = Field(default=None, min_length=8, max_length=100)


class VideoJobRequest(UserURL):
    pass


class CompareRequest(BaseModel):
    topic: str = Field(min_length=2, max_length=1000)
    video_ids: list[str] = Field(min_length=2, max_length=5)

    @field_validator("video_ids")
    @classmethod
    def validate_video_ids(cls, values: list[str]) -> list[str]:
        if len(set(values)) != len(values):
            raise ValueError("video_ids must be unique")
        for value in values:
            if not __import__("re").fullmatch(r"[A-Za-z0-9_-]{11}", value):
                raise ValueError(f"Invalid video ID: {value}")
        return values


def _process_job(job_id: str, url: str) -> None:
    video_id = None
    try:
        video_id = extract_video_id(url)
        update_job(job_id, "PROCESSING", video_id)
        upsert_video(video_id, url, status="PROCESSING", error=None)
        transcript = fetch_transcript(url)
        result = ingest_transcript(transcript)
        upsert_video(
            video_id, url,
            language=transcript.get("language"),
            language_code=transcript.get("language_code"),
            is_generated=int(transcript.get("is_generated", False)),
            transcript_segments=len(transcript["segments"]),
            chunk_count=result["chunk_count"],
            status="READY", error=None,
        )
        update_job(job_id, "COMPLETED", video_id)
        logger.info("Ingested video=%s chunks=%s", video_id, result["chunk_count"])
    except Exception as exc:
        logger.exception("Ingestion failed for job=%s", job_id)
        if video_id:
            upsert_video(video_id, url, status="FAILED", error=str(exc))
        update_job(job_id, "FAILED", video_id, str(exc))


@app.get("/", tags=["system"])
def home():
    return {"service": "Tube Intelligence API", "version": app.version, "status": "ok"}


@app.get("/health", tags=["system"])
def health():
    return {"api": "ok", "ollama": ollama_health()}


@app.get("/ready", tags=["system"])
def ready():
    ollama = ollama_health()
    if ollama["status"] != "ok" or not ollama["model_available"]:
        raise HTTPException(503, {"status": "not_ready", "ollama": ollama})
    return {"status": "ready", "ollama": ollama}


@app.get("/metrics", tags=["system"], dependencies=[Depends(require_api_key)])
def metrics():
    requests = _metrics["requests"]
    return {
        **_metrics,
        "average_latency_ms": round(_metrics["total_latency_ms"] / requests, 2) if requests else 0.0,
        "ollama_model": OLLAMA_MODEL,
    }


@app.post("/api/v1/videos", status_code=status.HTTP_202_ACCEPTED, tags=["ingestion"], dependencies=[Depends(require_api_key)])
def ingest_video(data: VideoJobRequest, background_tasks: BackgroundTasks):
    video_id = extract_video_id(data.url)
    existing = get_video(video_id)
    if existing and existing.get("status") == "READY":
        return {"status": "already_indexed", "video_id": video_id}
    active = get_active_job(video_id)
    if active:
        return {"status": active["status"], "job_id": active["job_id"], "video_id": video_id}
    job_id = str(uuid.uuid4())
    upsert_video(video_id, data.url, status="PROCESSING", error=None)
    try:
        create_job(job_id, video_id)
    except sqlite3.IntegrityError:
        active = get_active_job(video_id)
        if active:
            return {"status": active["status"], "job_id": active["job_id"], "video_id": video_id}
        raise HTTPException(409, "An ingestion job already exists for this video")
    background_tasks.add_task(_process_job, job_id, data.url)
    return {"job_id": job_id, "video_id": video_id, "status": "QUEUED"}


@app.get("/api/v1/jobs/{job_id}", tags=["ingestion"], dependencies=[Depends(require_api_key)])
def job_status(job_id: str):
    job = get_job(job_id)
    if not job:
        raise HTTPException(404, "Job not found")
    return job


@app.get("/api/v1/videos/{video_id}", tags=["videos"], dependencies=[Depends(require_api_key)])
def video_status(video_id: str):
    if not __import__("re").fullmatch(r"[A-Za-z0-9_-]{11}", video_id):
        raise HTTPException(422, "Invalid video ID")
    video = get_video(video_id)
    if not video:
        raise HTTPException(404, "Video is not indexed")
    return video


@app.post("/youtube_url", tags=["legacy"], dependencies=[Depends(require_api_key)])
@app.post("/yourube_url", include_in_schema=False, dependencies=[Depends(require_api_key)])
def text_extractor(data: UserURL):
    try:
        video_id = extract_video_id(data.url)
        transcript = fetch_transcript(data.url)
        result = ingest_transcript(transcript)
        upsert_video(video_id, data.url, language=transcript.get("language"), language_code=transcript.get("language_code"), is_generated=int(transcript.get("is_generated", False)), transcript_segments=len(transcript["segments"]), chunk_count=result["chunk_count"], status="READY", error=None)
        return {"message": "Data stored successfully", "video_id": video_id, "chunk_count": result["chunk_count"]}
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(502, str(exc)) from exc
    except Exception as exc:
        logger.exception("Legacy ingestion failed")
        raise HTTPException(500, "Failed to ingest video") from exc


def _answer(query: UserQuery):
    video = get_video(query.video_id)
    if not video or video.get("status") != "READY":
        raise HTTPException(404, "Video is not indexed or is not ready")
    history = []
    if query.conversation_id:
        try:
            create_conversation(query.conversation_id, query.video_id)
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc
        history = get_messages(query.conversation_id, MAX_CONVERSATION_MESSAGES)
    try:
        retrieval = user_query(query.query, query.video_id)
        if not retrieval["sources"]:
            return {"answer": "I couldn't find enough relevant evidence in this video to answer that reliably.", "sources": [], "retrieval_confidence": 0.0, "conversation_id": query.conversation_id}
        answer = llama3_model(query.query, retrieval["context"], history)
        if query.conversation_id:
            add_message(query.conversation_id, "user", query.query)
            add_message(query.conversation_id, "assistant", answer)
        return {"answer": answer, "sources": retrieval["sources"], "retrieval_confidence": retrieval["retrieval_confidence"], "conversation_id": query.conversation_id}
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    except LookupError as exc:
        raise HTTPException(404, str(exc)) from exc
    except ConnectionError as exc:
        raise HTTPException(503, str(exc)) from exc
    except Exception as exc:
        logger.exception("Query failed")
        raise HTTPException(500, "Failed to answer query") from exc


@app.post("/query", tags=["legacy"], dependencies=[Depends(require_api_key)])
def ask_query(query: UserQuery):
    return _answer(query)


@app.post("/api/v1/query", tags=["qa"], dependencies=[Depends(require_api_key)])
def api_query(query: UserQuery):
    return _answer(query)


@app.post("/api/v1/compare", tags=["analysis"], dependencies=[Depends(require_api_key)])
def compare_videos(request: CompareRequest):
    sources = []
    try:
        for video_id in request.video_ids:
            video = get_video(video_id)
            if not video or video.get("status") != "READY":
                raise HTTPException(404, f"Video '{video_id}' is not indexed or is not ready")
            retrieval = user_query(request.topic, video_id)
            sources.append({"video_id": video_id, "sources": retrieval["sources"], "context": retrieval["context"]})
        evidence = "\n\n".join(f"VIDEO {item['video_id']}\n{item['context']}" for item in sources if item["context"])
        if not evidence:
            return {"topic": request.topic, "video_ids": request.video_ids, "analysis": "There is not enough evidence in the selected videos to compare this topic.", "evidence": []}
        answer = chat([
            {"role": "system", "content": "Compare only the supplied video evidence. Never invent facts. Clearly separate agreements, differences, unique points and contradictions."},
            {"role": "user", "content": f"Topic: {request.topic}\n\n{evidence}"},
        ], temperature=0.1)
        return {"topic": request.topic, "video_ids": request.video_ids, "analysis": answer, "evidence": [{"video_id": s["video_id"], "sources": s["sources"]} for s in sources]}
    except HTTPException:
        raise
    except LookupError as exc:
        raise HTTPException(404, str(exc)) from exc
    except ConnectionError as exc:
        raise HTTPException(503, str(exc)) from exc
    except Exception as exc:
        logger.exception("Comparison failed")
        raise HTTPException(500, "Failed to compare videos") from exc


@app.post("/api/v1/videos/{video_id}/summary", tags=["analysis"], dependencies=[Depends(require_api_key)])
def video_summary(video_id: str):
    if not __import__("re").fullmatch(r"[A-Za-z0-9_-]{11}", video_id):
        raise HTTPException(422, "Invalid video ID")
    video = get_video(video_id)
    if not video or video.get("status") != "READY":
        raise HTTPException(404, "Video is not indexed or is not ready")
    try:
        collection = get_collection(video_id)
        data = collection.get(include=["documents", "metadatas"])
        pairs = list(zip(data.get("documents", []), data.get("metadatas", [])))
        if not pairs:
            raise HTTPException(404, "Video has no indexed transcript chunks")
        step = max(1, len(pairs) // 8)
        sample = pairs[::step][:12]
        context = "\n\n".join(f"[{m.get('start_time', 0):.1f}s] {d}" for d, m in sample)
        return {"video_id": video_id, "summary": generate_summary(context)}
    except HTTPException:
        raise
    except ConnectionError as exc:
        raise HTTPException(503, str(exc)) from exc
    except LookupError as exc:
        raise HTTPException(404, str(exc)) from exc
    except Exception as exc:
        logger.exception("Summary failed")
        raise HTTPException(500, "Failed to generate summary") from exc
