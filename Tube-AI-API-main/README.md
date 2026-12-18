# Tube Intelligence API

A production-oriented YouTube intelligence backend that turns long-form video transcripts into a timestamp-aware, grounded knowledge source.

## Why this version is different

This is not just `transcript -> embeddings -> LLM`. The system adds production-minded retrieval, reliability, API, and observability layers:

- Robust YouTube URL/ID validation
- Timestamp-preserving transcript ingestion
- Metadata-rich, overlap-aware chunking
- Idempotent ChromaDB upserts with cosine distance
- Semantic retrieval plus lexical reranking
- Retrieval confidence thresholding to reduce unsupported answers
- Grounded answers with timestamped source evidence
- Persistent conversation history with video ownership checks
- Async ingestion jobs and duplicate-job protection
- Automatic summaries and key takeaways
- Cross-video evidence comparison
- API-key protection when enabled
- Liveness and readiness endpoints
- Basic latency/error metrics
- SQLite application metadata + Chroma vector storage
- Automated tests for ingestion, retrieval and API responses
- Docker-ready deployment
- Local Ollama/Llama inference

## Architecture

```text
Client
  |
  v
FastAPI
  |
  +--> SQLite: videos / jobs / conversations / messages
  |
  +--> Ingestion Job
  |      -> YouTube transcript + timestamps
  |      -> timestamp-aware chunks
  |      -> Sentence Transformer embeddings
  |      -> ChromaDB (cosine)
  |
  +--> Query
         -> semantic retrieval
         -> lexical reranking
         -> confidence threshold
         -> grounded context
         -> Ollama/Llama
         -> answer + evidence + timestamps
```

## Requirements

- Python 3.11 recommended for the ML stack
- Ollama running locally
- `llama3.2` model available

## Local setup

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements-dev.txt
```

Copy `.env.example` to `.env`, then install/run Ollama:

```bash
ollama pull llama3.2
```

Start the API:

```bash
uvicorn app:app --reload
```

Swagger UI: `http://127.0.0.1:8000/docs`

## Tests

```bash
pytest -q
python -m compileall -q .
```

The test suite covers URL validation, timestamp chunking, transcript extraction, idempotent vector upserts, retrieval/reranking, database integrity, conversation isolation, request validation, and API error behavior.

## API

### Health

- `GET /health` — liveness + Ollama status
- `GET /ready` — readiness; returns `503` when the configured Ollama model is unavailable
- `GET /metrics` — basic request/latency/error metrics

### Ingestion

`POST /api/v1/videos`

```json
{"url":"https://www.youtube.com/watch?v=dQw4w9WgXcQ"}
```

Returns a job ID. Poll:

`GET /api/v1/jobs/{job_id}`

### Question answering

`POST /api/v1/query`

```json
{
  "query": "What is retrieval augmented generation?",
  "video_id": "dQw4w9WgXcQ",
  "conversation_id": "optional-session-id"
}
```

The response contains the answer, retrieval confidence, and source chunks with timestamps.

### Summary

`POST /api/v1/videos/{video_id}/summary`

Generates a concise factual summary and key takeaways from representative transcript sections.

### Cross-video comparison

`POST /api/v1/compare`

```json
{
  "topic": "How does RAG improve LLM answers?",
  "video_ids": ["dQw4w9WgXcQ", "9bZkp7q19f0"]
}
```

The comparison is grounded in evidence retrieved separately from each video.

## Optional API security

Set:

```env
TUBE_AI_API_KEY=replace-with-a-secret
```

Then send:

```text
X-API-Key: replace-with-a-secret
```

Keep `.env` out of source control.

## Storage

SQLite stores application metadata. ChromaDB stores transcript embeddings and metadata. Both are local by default and ignored by Git.

## Production considerations

For a larger deployment, move SQLite to PostgreSQL, replace in-process `BackgroundTasks` with a durable worker queue, put Chroma behind a managed/server deployment, add distributed metrics/tracing, and put the API behind an authenticated gateway.

## Backward compatibility

Use `/youtube_url` for synchronous ingestion. The original `/yourube_url` spelling and `/query` remain available for existing clients. New development should use the `/api/v1/*` endpoints.
