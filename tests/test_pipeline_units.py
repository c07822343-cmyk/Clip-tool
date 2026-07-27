"""Unit tests that run without network, ffmpeg, Whisper or Ollama."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.services import analyzer  # noqa: E402
from app.services.jobs import JobRegistry  # noqa: E402
from app.services.transcriber import Segment, Transcript, write_srt  # noqa: E402
from app.utils import (  # noqa: E402
    dedupe_preserving_order,
    format_timestamp,
    is_probable_youtube_url,
    parse_timestamp,
    slugify,
)


# --------------------------- utils ---------------------------------------

@pytest.mark.parametrize(
    "raw,expected",
    [
        ("Hello, World!", "Hello-World"),
        ("  spaced   out  ", "spaced-out"),
        ("émoji ✨ title", "emoji-title"),
        ("", "video"),
        ("///", "video"),
    ],
)
def test_slugify(raw, expected):
    assert slugify(raw) == expected


def test_slugify_avoids_windows_reserved_names():
    assert slugify("CON").startswith("_")
    assert slugify("nul").startswith("_")


@pytest.mark.parametrize(
    "seconds,expected",
    [(0, "00:00:00"), (61, "00:01:01"), (3661, "01:01:01"), (-5, "00:00:00")],
)
def test_format_timestamp(seconds, expected):
    assert format_timestamp(seconds) == expected


def test_format_timestamp_millis():
    assert format_timestamp(1.5, millis=True, comma=True) == "00:00:01,500"


@pytest.mark.parametrize(
    "raw,expected",
    [("90", 90.0), ("1:30", 90.0), ("00:01:30", 90.0), ("00:00:01.5", 1.5), (42, 42.0)],
)
def test_parse_timestamp(raw, expected):
    assert parse_timestamp(raw) == pytest.approx(expected)


def test_parse_timestamp_rejects_garbage():
    with pytest.raises(ValueError):
        parse_timestamp("not-a-time")
    with pytest.raises(ValueError):
        parse_timestamp("")


@pytest.mark.parametrize(
    "url,ok",
    [
        ("https://www.youtube.com/watch?v=abc", True),
        ("https://youtu.be/abc", True),
        ("http://m.youtube.com/watch?v=abc", True),
        ("https://vimeo.com/123", False),
        ("file:///etc/passwd", False),
        ("not a url", False),
    ],
)
def test_youtube_url_validation(url, ok):
    assert is_probable_youtube_url(url) is ok


def test_dedupe_preserves_order():
    assert dedupe_preserving_order([" a ", "b", "a", "", "c"]) == ["a", "b", "c"]


# --------------------------- transcript -----------------------------------

def _transcript() -> Transcript:
    lines = [
        "Welcome back to the show, today we have a wild story for you.",
        "This is the single biggest mistake people make with their money.",
        "It is absolutely shocking how many people get this completely wrong.",
        "Here is why that happens, and the data behind it is surprising.",
        "In 2019 a study found that 73 percent of people never check this.",
        "So what should you actually do instead? Let me explain the framework.",
        "First, you write down every recurring charge you have.",
        "Second, you cancel anything you have not used in thirty days.",
        "Third, you automate the savings so you never see the money.",
        "That simple system changed everything for me, honestly.",
    ]
    segments = [Segment(index=i, start=i * 8.0, end=(i + 1) * 8.0, text=text) for i, text in enumerate(lines)]
    return Transcript(segments=segments, language="en", duration=80.0)


def test_transcript_text_and_slice():
    transcript = _transcript()
    assert "Welcome back" in transcript.text
    sliced = transcript.slice(10.0, 30.0)
    assert sliced and all(s.end > 10.0 and s.start < 30.0 for s in sliced)
    assert transcript.text_between(0, 8).startswith("Welcome back")


def test_transcript_roundtrip():
    original = _transcript()
    restored = Transcript.from_dict(json.loads(json.dumps(original.to_dict())))
    assert len(restored.segments) == len(original.segments)
    assert restored.language == original.language


def test_write_srt_offsets(tmp_path):
    transcript = _transcript()
    path = write_srt(transcript.segments[2:4], tmp_path / "out.srt", offset=16.0)
    content = path.read_text(encoding="utf-8")
    assert content.startswith("1\n00:00:00,000 --> ")
    assert "-->" in content


# --------------------------- analyzer -------------------------------------

def test_heuristic_finds_clips_without_llm():
    clips = analyzer.find_clips(_transcript(), num_clips=2, mode="viral", use_llm=False)
    assert 1 <= len(clips) <= 2
    for clip in clips:
        assert clip.end > clip.start
        assert clip.title
        assert clip.caption
        assert clip.transcript_snippet


def test_clips_do_not_overlap():
    clips = analyzer.find_clips(_transcript(), num_clips=3, mode="insights", use_llm=False)
    ordered = sorted(clips, key=lambda c: c.start)
    for a, b in zip(ordered, ordered[1:]):
        overlap = max(0.0, min(a.end, b.end) - max(a.start, b.start))
        assert overlap / min(a.duration, b.duration) <= 0.2


def test_custom_mode_biases_toward_prompt_terms():
    clips = analyzer.find_clips(
        _transcript(), num_clips=1, mode="custom",
        custom_prompt="savings automation framework", use_llm=False,
    )
    assert len(clips) == 1


def test_duration_bounds_respected():
    from app import config

    for clip in analyzer.find_clips(_transcript(), num_clips=3, mode="viral", use_llm=False):
        assert clip.duration <= config.MAX_CLIP_SECONDS + 1


def test_short_video_still_produces_a_clip():
    """A video shorter than MIN_CLIP_SECONDS (a Short) must not yield zero clips."""
    tr = Transcript([Segment(0, 0.0, 6.0, "A tiny short with a shocking money fact.")], "en", 6.0)
    clips = analyzer.find_clips(tr, num_clips=3, mode="viral", use_llm=False)
    assert len(clips) >= 1
    assert clips[0].end <= 6.5


def test_clips_never_exceed_video_duration():
    lines = [f"Line {i} with money data and surprising results." for i in range(10)]
    tr = Transcript([Segment(i, i * 5.0, (i + 1) * 5.0, t) for i, t in enumerate(lines)], "en", 50.0)
    for clip in analyzer.find_clips(tr, num_clips=5, mode="viral", use_llm=False):
        assert clip.start >= 0.0
        assert clip.end <= 50.01


def test_num_clips_is_clamped_to_configured_max():
    from app import config

    lines = [f"Sentence {i} money shocking data results." for i in range(60)]
    tr = Transcript([Segment(i, i * 6.0, (i + 1) * 6.0, t) for i, t in enumerate(lines)], "en", 360.0)
    clips = analyzer.find_clips(tr, num_clips=999, mode="viral", use_llm=False)
    assert len(clips) <= config.MAX_CLIPS_PER_VIDEO


def test_unicode_transcript_produces_titles():
    tr = Transcript(
        [Segment(i, i * 9.0, (i + 1) * 9.0, f"日本語 {i} 🔥 émoji surprising money data.") for i in range(6)],
        "ja", 54.0,
    )
    clips = analyzer.find_clips(tr, num_clips=2, mode="viral", use_llm=False)
    assert clips and all(c.title for c in clips)


def test_unique_dir_avoids_collisions(tmp_path):
    from app.utils import unique_dir

    dirs = {unique_dir(tmp_path, "same") for _ in range(3)}
    assert len(dirs) == 3


def test_llm_json_parsing_variants():
    payloads = [
        '{"clips":[{"start":"00:00:10","end":"00:00:45","title":"T","caption":"C"}]}',
        '```json\n{"clips":[{"start":"10","end":"45","title":"T"}]}\n```',
        'Sure! Here you go: [{"start":"00:00:10","end":"00:00:45","title":"T"}] Hope that helps.',
        '{"segments":[{"start":10,"end":45,"title":"T"}]}',
    ]
    for payload in payloads:
        items = analyzer._parse_llm_json(payload)
        assert items and items[0].get("start") is not None


def test_llm_json_parsing_handles_garbage():
    assert analyzer._parse_llm_json("") == []
    assert analyzer._parse_llm_json("no json at all") == []


def test_candidate_from_llm_rejects_bad_ranges():
    transcript = _transcript()
    assert analyzer._candidate_from_llm({"start": "00:00:30", "end": "00:00:10"}, transcript) is None
    assert analyzer._candidate_from_llm({"start": "bad", "end": "00:00:10"}, transcript) is None
    good = analyzer._candidate_from_llm({"start": "00:00:10", "end": "00:00:50", "title": "X"}, transcript)
    assert good is not None and good.source == "llm"


def test_empty_transcript_raises():
    with pytest.raises(analyzer.AnalysisError):
        analyzer.find_clips(Transcript([], "en", 0), num_clips=1, use_llm=False)


def test_available_modes_shape():
    modes = analyzer.available_modes()
    assert {m["id"] for m in modes} == {"viral", "insights", "custom"}


# --------------------------- jobs -----------------------------------------

def test_job_registry_progress_and_logs():
    registry = JobRegistry(max_jobs=3)
    job = registry.create(["https://youtu.be/a", "https://youtu.be/b"], {"clips_per_video": 2})
    assert registry.get(job.id) is job
    assert job.overall_progress == 0.0

    job.videos[0].status = "done"
    assert job.overall_progress == pytest.approx(0.5)

    job.log("hello")
    entries = job.logs_since(0)
    assert any(e["message"] == "hello" for e in entries)
    assert job.logs_since(entries[-1]["seq"]) == []


def test_job_registry_evicts_old_jobs():
    registry = JobRegistry(max_jobs=2)
    first = registry.create(["https://youtu.be/a"], {})
    registry.create(["https://youtu.be/b"], {})
    registry.create(["https://youtu.be/c"], {})
    assert registry.get(first.id) is None
    assert len(registry.list()) == 2


def test_job_cancellation_flag():
    registry = JobRegistry()
    job = registry.create(["https://youtu.be/a"], {})
    assert not job.cancelled
    job.cancel()
    assert job.cancelled
