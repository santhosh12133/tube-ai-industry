import re

from config import FINAL_CONTEXT_K, RETRIEVAL_K, RETRIEVAL_THRESHOLD
from services.embedding import get_collection, get_embedding_model


def _tokens(text: str) -> set[str]:
    return {t for t in re.findall(r"[\w-]+", text.lower()) if len(t) > 2}


def format_timestamp(seconds: float) -> str:
    seconds = max(0, int(float(seconds or 0)))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def user_query(user_input: str, video_id: str, top_k: int = RETRIEVAL_K) -> dict:
    question = user_input.strip()
    if len(question) < 2:
        raise ValueError("Query must contain at least 2 characters")
    collection = get_collection(video_id)
    if collection.count() == 0:
        return {"sources": [], "context": "", "retrieval_confidence": 0.0}

    encoded = get_embedding_model().encode(question, normalize_embeddings=True)
    query_embedding = encoded.tolist() if hasattr(encoded, "tolist") else encoded
    result_count = min(max(int(top_k), FINAL_CONTEXT_K), collection.count())
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=result_count,
        include=["documents", "metadatas", "distances"],
    )
    docs = results.get("documents", [[]])[0]
    metas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]
    q_tokens = _tokens(question)
    candidates = []
    for doc, meta, distance in zip(docs, metas, distances):
        lexical = len(q_tokens & _tokens(doc)) / max(1, len(q_tokens))
        # Collections are created with cosine distance: 0 = identical, 2 = opposite.
        semantic = max(0.0, min(1.0, 1.0 - float(distance)))
        score = 0.80 * semantic + 0.20 * lexical
        candidates.append({
            "text": doc,
            "metadata": meta or {},
            "distance": round(float(distance), 6),
            "relevance_score": round(score, 4),
        })
    candidates.sort(key=lambda x: x["relevance_score"], reverse=True)
    selected = [x for x in candidates if x["relevance_score"] >= RETRIEVAL_THRESHOLD][:FINAL_CONTEXT_K]
    context = "\n\n".join(
        f"[Source {i + 1} | {format_timestamp(x['metadata'].get('start_time', 0))}-{format_timestamp(x['metadata'].get('end_time', 0))}]\n{x['text']}"
        for i, x in enumerate(selected)
    )
    return {
        "sources": selected,
        "context": context,
        "retrieval_confidence": round(max((x["relevance_score"] for x in selected), default=0.0), 4),
    }
