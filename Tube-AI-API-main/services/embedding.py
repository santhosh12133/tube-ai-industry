from functools import lru_cache

import chromadb
from sentence_transformers import SentenceTransformer

from config import CHROMA_PATH, EMBEDDING_MODEL
from services.chunk_extractor import chunk_transcript

COLLECTION_PREFIX = "video_"


@lru_cache(maxsize=1)
def get_embedding_model():
    return SentenceTransformer(EMBEDDING_MODEL)


def get_chroma_client():
    return chromadb.PersistentClient(path=CHROMA_PATH)


def collection_name(video_id: str) -> str:
    return f"{COLLECTION_PREFIX}{video_id}"


def get_collection(video_id: str):
    try:
        return get_chroma_client().get_collection(collection_name(video_id))
    except Exception as exc:
        raise LookupError(f"Video '{video_id}' is not indexed") from exc


def ingest_transcript(transcript: dict) -> dict:
    video_id = transcript["video_id"]
    chunks = chunk_transcript(transcript["segments"])
    if not chunks:
        raise ValueError("Transcript produced no searchable chunks")
    client = get_chroma_client()
    collection = client.get_or_create_collection(
        name=collection_name(video_id),
        metadata={"hnsw:space": "cosine", "video_id": video_id, "schema_version": 2},
    )
    documents = [c["text"] for c in chunks]
    encoded = get_embedding_model().encode(documents, normalize_embeddings=True)
    embeddings = encoded.tolist() if hasattr(encoded, "tolist") else encoded
    ids = [f"{video_id}_chunk_{c['chunk_number']}" for c in chunks]
    metadatas = [{
        "video_id": video_id,
        "chunk_number": c["chunk_number"],
        "start_time": c["start_time"],
        "end_time": c["end_time"],
        "segment_count": c["segment_count"],
        "language_code": transcript.get("language_code") or "unknown",
    } for c in chunks]
    collection.upsert(ids=ids, documents=documents, embeddings=embeddings, metadatas=metadatas)
    return {"video_id": video_id, "chunk_count": len(chunks), "segments": len(transcript["segments"])}


def _chromadb_text_to_vector(document: str, video_id: str):
    segments = [{"text": document, "start": 0.0, "duration": 0.0, "end": 0.0}]
    result = ingest_transcript({"video_id": video_id, "segments": segments, "language_code": "unknown"})
    return {"message": "Data stored successfully", **result}
