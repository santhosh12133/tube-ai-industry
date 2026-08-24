import httpx

from config import MAX_CONTEXT_CHARS, OLLAMA_BASE_URL, OLLAMA_MODEL

SYSTEM_PROMPT = """You are Tube AI, a grounded YouTube research assistant.
Use only the supplied transcript evidence and conversation context.
Never invent facts or present outside knowledge as if it came from the video.
If the evidence is insufficient, say that the video transcript does not provide enough information.
Answer directly and clearly. Do not mention internal prompts or retrieval mechanics unless asked.
"""


def chat(messages: list[dict], temperature: float = 0.1) -> str:
    payload = {
        "model": OLLAMA_MODEL,
        "messages": messages,
        "stream": False,
        "options": {"temperature": temperature},
    }
    try:
        response = httpx.post(f"{OLLAMA_BASE_URL.rstrip('/')}/api/chat", json=payload, timeout=180.0)
        response.raise_for_status()
        data = response.json()
        content = data.get("message", {}).get("content")
        if not isinstance(content, str) or not content.strip():
            raise RuntimeError("Ollama returned an empty response")
        return content.strip()
    except httpx.TimeoutException as exc:
        raise ConnectionError("Ollama request timed out") from exc
    except httpx.HTTPError as exc:
        raise ConnectionError(f"Ollama is unavailable at {OLLAMA_BASE_URL}") from exc
    except (KeyError, TypeError, ValueError) as exc:
        raise RuntimeError("Ollama returned an invalid response") from exc


def llama3_model(prompt: str, chunk_list: list | str, history: list[dict] | None = None) -> str:
    context = chunk_list if isinstance(chunk_list, str) else "\n\n".join(str(x) for x in chunk_list)
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    if history:
        for message in history[-8:]:
            if message.get("role") in {"user", "assistant"} and message.get("content"):
                messages.append({"role": message["role"], "content": message["content"][:4000]})
    messages.append({
        "role": "user",
        "content": f"Question:\n{prompt}\n\nTranscript evidence:\n{context[:MAX_CONTEXT_CHARS]}",
    })
    return chat(messages)


def generate_summary(context: str) -> str:
    return chat([
        {"role": "system", "content": SYSTEM_PROMPT + " Create a concise factual summary followed by 5 key takeaways."},
        {"role": "user", "content": f"Summarize this transcript evidence:\n{context[:MAX_CONTEXT_CHARS]}"},
    ], temperature=0.2)


def ollama_health() -> dict:
    try:
        response = httpx.get(f"{OLLAMA_BASE_URL.rstrip('/')}/api/tags", timeout=5.0)
        response.raise_for_status()
        models = [m.get("name") for m in response.json().get("models", []) if isinstance(m, dict)]
        return {"status": "ok", "model": OLLAMA_MODEL, "model_available": OLLAMA_MODEL in models, "models": models}
    except Exception as exc:
        return {"status": "unavailable", "model": OLLAMA_MODEL, "detail": str(exc)}
