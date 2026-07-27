"""Central configuration for Clip-tool.

Every setting can be overridden with an environment variable so the app stays
usable without editing code. Defaults are chosen so that a fresh clone works
out of the box on Windows, macOS and Linux.
"""

from __future__ import annotations

import os
from pathlib import Path


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw)
    except ValueError:
        return default


# --- Paths -----------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = Path(os.getenv("CLIPTOOL_OUTPUT_DIR", BASE_DIR / "output")).resolve()
DOWNLOAD_DIR = Path(os.getenv("CLIPTOOL_DOWNLOAD_DIR", BASE_DIR / "downloads")).resolve()
CACHE_DIR = Path(os.getenv("CLIPTOOL_CACHE_DIR", BASE_DIR / ".cache")).resolve()
STATIC_DIR = Path(__file__).resolve().parent / "static"

for _p in (OUTPUT_DIR, DOWNLOAD_DIR, CACHE_DIR):
    _p.mkdir(parents=True, exist_ok=True)


# --- Server ----------------------------------------------------------------

HOST = os.getenv("CLIPTOOL_HOST", "127.0.0.1")
PORT = _env_int("CLIPTOOL_PORT", 8000)


# --- Download --------------------------------------------------------------

# yt-dlp format selector. Capped at 1080p by default: bigger files make
# transcription and clipping slower without improving the result much.
MAX_HEIGHT = _env_int("CLIPTOOL_MAX_HEIGHT", 1080)
YTDLP_FORMAT = os.getenv(
    "CLIPTOOL_YTDLP_FORMAT",
    f"bestvideo[height<={MAX_HEIGHT}][ext=mp4]+bestaudio[ext=m4a]/"
    f"best[height<={MAX_HEIGHT}][ext=mp4]/best",
)
# Refuse absurdly long videos so a typo does not eat the whole afternoon.
MAX_VIDEO_SECONDS = _env_int("CLIPTOOL_MAX_VIDEO_SECONDS", 4 * 60 * 60)


# --- Transcription ---------------------------------------------------------

# tiny | base | small | medium | large-v3  (small is the sweet spot on CPU)
WHISPER_MODEL = os.getenv("CLIPTOOL_WHISPER_MODEL", "small")
WHISPER_DEVICE = os.getenv("CLIPTOOL_WHISPER_DEVICE", "auto")  # auto|cpu|cuda
WHISPER_COMPUTE_TYPE = os.getenv("CLIPTOOL_WHISPER_COMPUTE_TYPE", "")  # "" = auto
WHISPER_LANGUAGE = os.getenv("CLIPTOOL_WHISPER_LANGUAGE", "") or None
WHISPER_BEAM_SIZE = _env_int("CLIPTOOL_WHISPER_BEAM_SIZE", 1)


# --- Local LLM (Ollama) ----------------------------------------------------

OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")
OLLAMA_MODEL = os.getenv("CLIPTOOL_OLLAMA_MODEL", "llama3.2")
OLLAMA_TIMEOUT = _env_int("CLIPTOOL_OLLAMA_TIMEOUT", 300)
# When Ollama is unreachable the pipeline silently falls back to the built-in
# heuristic scorer instead of failing the job.
ALLOW_HEURISTIC_FALLBACK = _env_bool("CLIPTOOL_ALLOW_HEURISTIC_FALLBACK", True)


# --- Clipping --------------------------------------------------------------

MIN_CLIP_SECONDS = _env_int("CLIPTOOL_MIN_CLIP_SECONDS", 15)
MAX_CLIP_SECONDS = _env_int("CLIPTOOL_MAX_CLIP_SECONDS", 75)
TARGET_CLIP_SECONDS = _env_int("CLIPTOOL_TARGET_CLIP_SECONDS", 40)
# Padding added around the detected segment so clips do not start mid-word.
CLIP_PAD_BEFORE = float(os.getenv("CLIPTOOL_CLIP_PAD_BEFORE", "0.4"))
CLIP_PAD_AFTER = float(os.getenv("CLIPTOOL_CLIP_PAD_AFTER", "0.8"))

FFMPEG_BINARY = os.getenv("CLIPTOOL_FFMPEG", "ffmpeg")
FFPROBE_BINARY = os.getenv("CLIPTOOL_FFPROBE", "ffprobe")
FFMPEG_ENCODE_PRESET = os.getenv("CLIPTOOL_FFMPEG_PRESET", "veryfast")
FFMPEG_CRF = _env_int("CLIPTOOL_FFMPEG_CRF", 20)


# --- Limits ----------------------------------------------------------------

MAX_URLS_PER_JOB = _env_int("CLIPTOOL_MAX_URLS", 10)
MAX_CLIPS_PER_VIDEO = _env_int("CLIPTOOL_MAX_CLIPS", 10)
KEEP_SOURCE_VIDEO = _env_bool("CLIPTOOL_KEEP_SOURCE_VIDEO", True)
MAX_LOG_LINES = _env_int("CLIPTOOL_MAX_LOG_LINES", 2000)
