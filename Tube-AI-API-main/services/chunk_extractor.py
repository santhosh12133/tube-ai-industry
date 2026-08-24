from urllib.parse import parse_qs, urlparse
import re

from config import CHUNK_OVERLAP_SEGMENTS, CHUNK_SIZE, DEFAULT_LANGUAGES

VIDEO_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")
YOUTUBE_HOSTS = {"youtube.com", "www.youtube.com", "m.youtube.com", "youtu.be", "www.youtu.be"}


def extract_video_id(url_or_id: str) -> str:
    if not isinstance(url_or_id, str):
        raise ValueError("YouTube URL or video ID must be a string")
    value = url_or_id.strip()
    if VIDEO_ID_RE.fullmatch(value):
        return value
    try:
        parsed = urlparse(value)
    except ValueError as exc:
        raise ValueError("Invalid YouTube URL or video ID") from exc
    host = parsed.netloc.lower().split(":")[0]
    if host not in YOUTUBE_HOSTS:
        raise ValueError("Invalid YouTube URL or video ID")
    path = parsed.path.strip("/")
    candidate = ""
    if host.endswith("youtu.be"):
        candidate = path.split("/")[0]
    elif path == "watch":
        candidate = parse_qs(parsed.query).get("v", [""])[0]
    elif path.startswith(("shorts/", "embed/", "live/")):
        candidate = path.split("/")[1]
    if not VIDEO_ID_RE.fullmatch(candidate):
        raise ValueError("Invalid YouTube URL or video ID")
    return candidate


def fetch_transcript(url_or_id: str, languages: list[str] | None = None) -> dict:
    video_id = extract_video_id(url_or_id)
    from youtube_transcript_api import YouTubeTranscriptApi

    api = YouTubeTranscriptApi()
    try:
        transcript = api.fetch(video_id, languages=languages or DEFAULT_LANGUAGES)
    except Exception as exc:
        raise RuntimeError(f"Unable to fetch transcript for video '{video_id}'") from exc

    segments = []
    for item in transcript:
        text = str(getattr(item, "text", "") or "").strip()
        if not text:
            continue
        start = max(0.0, float(getattr(item, "start", 0.0)))
        duration = max(0.0, float(getattr(item, "duration", 0.0)))
        segments.append({"text": text, "start": start, "duration": duration, "end": start + duration})
    if not segments:
        raise ValueError("No transcript segments were returned for this video")
    return {
        "video_id": video_id,
        "language": getattr(transcript, "language", None),
        "language_code": getattr(transcript, "language_code", None),
        "is_generated": bool(getattr(transcript, "is_generated", False)),
        "segments": segments,
        "text": " ".join(s["text"] for s in segments),
    }


def chunk_transcript(segments: list[dict], chunk_size: int = CHUNK_SIZE, overlap_segments: int = CHUNK_OVERLAP_SEGMENTS) -> list[dict]:
    if chunk_size < 1:
        raise ValueError("chunk_size must be greater than zero")
    if overlap_segments < 0:
        raise ValueError("overlap_segments cannot be negative")
    if not segments:
        return []

    chunks: list[dict] = []
    current: list[dict] = []
    current_len = 0
    index = 0

    for raw in segments:
        text = str(raw.get("text", "")).strip()
        if not text:
            continue
        segment = {
            "text": text,
            "start": max(0.0, float(raw.get("start", 0.0))),
            "duration": max(0.0, float(raw.get("duration", 0.0))),
            "end": max(0.0, float(raw.get("end", raw.get("start", 0.0) + raw.get("duration", 0.0)))),
        }
        text_len = len(text) + (1 if current else 0)
        if current and current_len + text_len > chunk_size:
            chunks.append(_make_chunk(current, index))
            index += 1
            current = current[-min(overlap_segments, len(current)):] if overlap_segments else []
            current_len = sum(len(s["text"]) + 1 for s in current)
        current.append(segment)
        current_len += len(text) + 1

    if current:
        chunks.append(_make_chunk(current, index))
    return chunks


def _make_chunk(segments: list[dict], index: int) -> dict:
    return {
        "text": " ".join(s["text"] for s in segments),
        "chunk_number": index,
        "start_time": segments[0]["start"],
        "end_time": max(segments[-1]["end"], segments[-1]["start"]),
        "segment_count": len(segments),
    }


def chunk_extractor(url: str) -> dict:
    return fetch_transcript(url)
