"""Local speech-to-text using faster-whisper (CTranslate2 Whisper).

faster-whisper is chosen over openai-whisper because it is 3-5x faster on CPU,
uses far less RAM, needs no PyTorch install, and exposes word-level timestamps
that let us snap clips to sentence boundaries.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Callable, Iterable

from .. import config
from ..utils import format_timestamp

ProgressFn = Callable[[float, str], None]
LogFn = Callable[[str], None]

_MODEL_CACHE: dict[tuple, object] = {}


@dataclass
class Segment:
    index: int
    start: float
    end: float
    text: str

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Transcript:
    segments: list[Segment]
    language: str
    duration: float

    @property
    def text(self) -> str:
        return " ".join(s.text for s in self.segments).strip()

    def to_dict(self) -> dict:
        return {
            "language": self.language,
            "duration": self.duration,
            "segments": [s.to_dict() for s in self.segments],
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Transcript":
        return cls(
            segments=[Segment(**s) for s in data.get("segments", [])],
            language=data.get("language", "unknown"),
            duration=float(data.get("duration") or 0.0),
        )

    def slice(self, start: float, end: float) -> list[Segment]:
        """Segments that overlap the [start, end] window."""
        return [s for s in self.segments if s.end > start and s.start < end]

    def text_between(self, start: float, end: float) -> str:
        return " ".join(s.text for s in self.slice(start, end)).strip()

    def numbered_lines(self, max_chars: int | None = None) -> str:
        """Transcript rendered for LLM consumption: `[mm:ss] text`."""
        lines: list[str] = []
        used = 0
        for seg in self.segments:
            line = f"[{format_timestamp(seg.start)}] {seg.text}"
            if max_chars is not None and used + len(line) > max_chars:
                break
            lines.append(line)
            used += len(line) + 1
        return "\n".join(lines)


class TranscriptionError(RuntimeError):
    pass


def _resolve_device() -> tuple[str, str]:
    """Pick (device, compute_type). CUDA when asked for and importable."""
    device = config.WHISPER_DEVICE.lower()
    if device == "auto":
        device = "cpu"
        try:  # pragma: no cover - depends on host hardware
            import ctranslate2

            if ctranslate2.get_cuda_device_count() > 0:
                device = "cuda"
        except Exception:
            device = "cpu"
    compute = config.WHISPER_COMPUTE_TYPE or ("float16" if device == "cuda" else "int8")
    return device, compute


def load_model(model_name: str | None = None, *, on_log: LogFn | None = None):
    """Load (and memoise) the Whisper model. First call downloads weights."""
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:  # pragma: no cover
        raise TranscriptionError(
            "faster-whisper is not installed. Run: pip install faster-whisper"
        ) from exc

    name = model_name or config.WHISPER_MODEL
    device, compute = _resolve_device()
    key = (name, device, compute)
    if key in _MODEL_CACHE:
        return _MODEL_CACHE[key]

    log = on_log or (lambda _m: None)
    log(f"Loading Whisper model '{name}' on {device} ({compute}). First run downloads weights (~1 min).")
    try:
        model = WhisperModel(name, device=device, compute_type=compute, download_root=str(config.CACHE_DIR / "whisper"))
    except Exception as exc:
        if device == "cuda":
            log(f"CUDA load failed ({exc}); falling back to CPU.")
            model = WhisperModel(name, device="cpu", compute_type="int8", download_root=str(config.CACHE_DIR / "whisper"))
        else:
            raise TranscriptionError(
                f"Could not load Whisper model '{name}': {exc}. "
                "Check your internet connection for the first-time model download."
            ) from exc
    _MODEL_CACHE[key] = model
    log(f"Whisper model '{name}' ready.")
    return model


def transcribe(
    video_path: Path,
    *,
    model_name: str | None = None,
    duration_hint: float = 0.0,
    cache_path: Path | None = None,
    on_progress: ProgressFn | None = None,
    on_log: LogFn | None = None,
) -> Transcript:
    """Transcribe a media file, caching the result next to the output."""
    log = on_log or (lambda _m: None)

    if cache_path and cache_path.exists():
        try:
            cached = Transcript.from_dict(json.loads(cache_path.read_text(encoding="utf-8")))
            if cached.segments:
                log(f"Reusing cached transcript ({len(cached.segments)} segments).")
                if on_progress:
                    on_progress(1.0, "Transcript loaded from cache")
                return cached
        except (json.JSONDecodeError, TypeError, KeyError):
            log("Cached transcript was unreadable; re-transcribing.")

    model = load_model(model_name, on_log=log)
    log(f"Transcribing {video_path.name} ...")

    try:
        raw_segments, info = model.transcribe(
            str(video_path),
            beam_size=config.WHISPER_BEAM_SIZE,
            language=config.WHISPER_LANGUAGE,
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 500},
            condition_on_previous_text=False,
        )
    except Exception as exc:
        raise TranscriptionError(f"Transcription failed for {video_path.name}: {exc}") from exc

    total = float(getattr(info, "duration", 0) or duration_hint or 0)
    segments = list(_collect(raw_segments, total, on_progress, log))

    if not segments:
        raise TranscriptionError(
            f"No speech detected in {video_path.name}. "
            "Clip detection needs spoken audio — music-only videos are not supported."
        )

    transcript = Transcript(
        segments=segments,
        language=str(getattr(info, "language", "") or "unknown"),
        duration=total or (segments[-1].end if segments else 0.0),
    )
    log(f"Transcribed {len(segments)} segments ({transcript.language}).")

    if cache_path:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(transcript.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")

    if on_progress:
        on_progress(1.0, "Transcription complete")
    return transcript


def _collect(raw_segments: Iterable, total: float, on_progress: ProgressFn | None, log: LogFn):
    index = 0
    last_reported = -1
    for seg in raw_segments:
        text = (seg.text or "").strip()
        if not text:
            continue
        yield Segment(index=index, start=float(seg.start), end=float(seg.end), text=text)
        index += 1
        if on_progress and total > 0:
            frac = min(float(seg.end) / total, 0.99)
            pct = int(frac * 100)
            if pct != last_reported:
                last_reported = pct
                on_progress(frac, f"Transcribing {pct}% ({format_timestamp(seg.end)} / {format_timestamp(total)})")
        if index % 50 == 0:
            log(f"  ...{index} segments transcribed ({format_timestamp(seg.end)})")


def write_srt(segments: list[Segment], path: Path, *, offset: float = 0.0) -> Path:
    """Write segments to an SRT file, shifting times by -offset (for clips)."""
    lines: list[str] = []
    counter = 1
    for seg in segments:
        start = max(0.0, seg.start - offset)
        end = max(start + 0.2, seg.end - offset)
        lines.append(str(counter))
        lines.append(
            f"{format_timestamp(start, millis=True, comma=True)} --> "
            f"{format_timestamp(end, millis=True, comma=True)}"
        )
        lines.append(_wrap_caption(seg.text))
        lines.append("")
        counter += 1
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def _wrap_caption(text: str, width: int = 32) -> str:
    """Narrow wrapping so burned-in subs never touch the frame edges."""
    words = text.split()
    lines: list[str] = []
    current = ""
    for word in words:
        if current and len(current) + len(word) + 1 > width:
            lines.append(current)
            current = word
        else:
            current = f"{current} {word}".strip()
    if current:
        lines.append(current)
    return "\n".join(lines[:3])
