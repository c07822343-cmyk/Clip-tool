"""Small shared helpers: naming, time formatting, subprocess plumbing."""

from __future__ import annotations

import re
import shutil
import subprocess
import unicodedata
from pathlib import Path
from typing import Callable, Iterable, Sequence

_SLUG_STRIP = re.compile(r"[^\w\s-]", re.UNICODE)
_SLUG_SPACES = re.compile(r"[-\s]+")

YOUTUBE_HOSTS = {
    "youtube.com",
    "www.youtube.com",
    "m.youtube.com",
    "music.youtube.com",
    "youtu.be",
    "www.youtu.be",
}


def slugify(value: str, *, max_length: int = 80, fallback: str = "video") -> str:
    """Filesystem-safe folder name that still resembles the original title."""
    value = unicodedata.normalize("NFKD", str(value))
    value = value.encode("ascii", "ignore").decode("ascii")
    value = _SLUG_STRIP.sub("", value).strip()
    value = _SLUG_SPACES.sub("-", value).strip("-.")
    # Windows reserves a handful of device names regardless of extension.
    if value.upper().split(".")[0] in {
        "CON", "PRN", "AUX", "NUL",
        *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10)),
    }:
        value = f"_{value}"
    value = value[:max_length].strip("-.")
    return value or fallback


def unique_dir(parent: Path, name: str) -> Path:
    """Return `parent/name`, appending -2, -3 ... if it already exists."""
    candidate = parent / name
    counter = 2
    while candidate.exists():
        candidate = parent / f"{name}-{counter}"
        counter += 1
    candidate.mkdir(parents=True, exist_ok=True)
    return candidate


def format_timestamp(seconds: float, *, millis: bool = False, comma: bool = False) -> str:
    """Seconds -> HH:MM:SS(.mmm). `comma=True` gives SRT style."""
    seconds = max(0.0, float(seconds))
    hours, rem = divmod(int(seconds), 3600)
    minutes, secs = divmod(rem, 60)
    if not millis:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    ms = int(round((seconds - int(seconds)) * 1000))
    if ms == 1000:  # rounding spill
        ms = 999
    sep = "," if comma else "."
    return f"{hours:02d}:{minutes:02d}:{secs:02d}{sep}{ms:03d}"


def parse_timestamp(value) -> float:
    """Accept 90, "90", "1:30", "00:01:30.5" -> 90.0 seconds."""
    if value is None:
        raise ValueError("empty timestamp")
    if isinstance(value, (int, float)):
        return max(0.0, float(value))
    text = str(value).strip().replace(",", ".")
    if not text:
        raise ValueError("empty timestamp")
    if ":" not in text:
        return max(0.0, float(text))
    parts = text.split(":")
    if len(parts) > 3:
        raise ValueError(f"bad timestamp: {value!r}")
    total = 0.0
    for part in parts:
        total = total * 60 + float(part or 0)
    return max(0.0, total)


def human_duration(seconds: float) -> str:
    seconds = int(max(0.0, seconds))
    if seconds < 60:
        return f"{seconds}s"
    minutes, secs = divmod(seconds, 60)
    if minutes < 60:
        return f"{minutes}m {secs:02d}s"
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h {minutes:02d}m"


def which(binary: str) -> str | None:
    return shutil.which(binary)


def run_command(
    args: Sequence[str],
    *,
    on_line: Callable[[str], None] | None = None,
    timeout: int | None = None,
) -> subprocess.CompletedProcess:
    """Run a command, streaming merged stdout/stderr to `on_line`.

    Raises RuntimeError with the tail of the output on a non-zero exit so the
    UI can show something more useful than "exit code 1".
    """
    process = subprocess.Popen(
        list(args),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )
    collected: list[str] = []
    assert process.stdout is not None
    try:
        for raw in process.stdout:
            line = raw.rstrip("\r\n")
            collected.append(line)
            if on_line and line.strip():
                on_line(line)
        process.wait(timeout=timeout)
    except Exception:
        process.kill()
        raise
    output = "\n".join(collected)
    if process.returncode != 0:
        tail = "\n".join(collected[-15:]) or "(no output)"
        raise RuntimeError(
            f"Command failed ({process.returncode}): {' '.join(args[:3])} ...\n{tail}"
        )
    return subprocess.CompletedProcess(args, process.returncode, output, "")


def is_probable_youtube_url(url: str) -> bool:
    from urllib.parse import urlparse

    try:
        parsed = urlparse(url.strip())
    except ValueError:
        return False
    if parsed.scheme not in {"http", "https"}:
        return False
    return (parsed.netloc or "").lower() in YOUTUBE_HOSTS


def dedupe_preserving_order(items: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        key = item.strip()
        if key and key not in seen:
            seen.add(key)
            out.append(key)
    return out
