import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest

from services.chunk_extractor import chunk_transcript, extract_video_id


def test_extract_video_id_variants():
    expected = "dQw4w9WgXcQ"
    urls = [
        f"https://www.youtube.com/watch?v={expected}&list=abc",
        f"https://youtu.be/{expected}?si=x",
        f"https://www.youtube.com/shorts/{expected}",
        f"https://www.youtube.com/embed/{expected}",
        f"https://www.youtube.com/live/{expected}?feature=share",
        expected,
    ]
    assert [extract_video_id(x) for x in urls] == [expected] * len(urls)


def test_rejects_invalid_youtube_urls():
    for value in ["", "abc", "https://example.com/watch?v=dQw4w9WgXcQ", "https://youtube.com/watch?v=short"]:
        with pytest.raises(ValueError):
            extract_video_id(value)


def test_chunking_preserves_timestamps_and_overlap():
    segments = [
        {"text": "one", "start": 0, "duration": 2, "end": 2},
        {"text": "two", "start": 2, "duration": 2, "end": 4},
        {"text": "three", "start": 4, "duration": 2, "end": 6},
    ]
    chunks = chunk_transcript(segments, chunk_size=8, overlap_segments=1)
    assert len(chunks) == 2
    assert chunks[0]["start_time"] == 0
    assert chunks[0]["end_time"] == 4
    assert chunks[1]["start_time"] == 2
    assert chunks[1]["end_time"] == 6
    assert chunks[1]["text"].startswith("two")


def test_chunking_handles_long_single_segment():
    segments = [{"text": "x" * 500, "start": 10, "duration": 5, "end": 15}]
    chunks = chunk_transcript(segments, chunk_size=100)
    assert len(chunks) == 1
    assert chunks[0]["start_time"] == 10
    assert chunks[0]["end_time"] == 15


def test_chunking_validates_arguments():
    with pytest.raises(ValueError):
        chunk_transcript([], chunk_size=0)
    with pytest.raises(ValueError):
        chunk_transcript([], overlap_segments=-1)
