"""YouTube download via yt-dlp (used as a Python library, not a subprocess)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from .. import config
from ..utils import slugify

ProgressFn = Callable[[float, str], None]
LogFn = Callable[[str], None]

_ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


@dataclass
class DownloadResult:
    video_path: Path
    title: str
    duration: float
    video_id: str
    url: str
    width: int = 0
    height: int = 0
    uploader: str = ""

    @property
    def aspect_ratio(self) -> float:
        if not self.height:
            return 16 / 9
        return self.width / self.height

    @property
    def is_vertical(self) -> bool:
        return bool(self.height) and self.height > self.width


class DownloadError(RuntimeError):
    pass


class _YtdlpLogger:
    """Adapter so yt-dlp's chatter lands in our job log."""

    def __init__(self, log: LogFn):
        self._log = log

    def debug(self, msg: str) -> None:
        text = _ANSI.sub("", str(msg)).strip()
        if not text or text.startswith("[debug]"):
            return
        if "[download]" in text and "%" in text:
            return  # handled by the progress hook
        self._log(text)

    def info(self, msg: str) -> None:
        self.debug(msg)

    def warning(self, msg: str) -> None:
        self._log(f"WARNING: {_ANSI.sub('', str(msg)).strip()}")

    def error(self, msg: str) -> None:
        self._log(f"ERROR: {_ANSI.sub('', str(msg)).strip()}")


def probe_metadata(url: str) -> dict:
    """Fetch metadata without downloading (used to validate + show titles)."""
    import yt_dlp

    opts = {
        "quiet": True,
        "no_warnings": True,
        "skip_download": True,
        "noplaylist": True,
        "socket_timeout": 30,
    }
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(url, download=False)
    if info.get("_type") == "playlist":
        entries = [e for e in (info.get("entries") or []) if e]
        if not entries:
            raise DownloadError(f"No playable video found at {url}")
        info = entries[0]
    return info


def download_video(
    url: str,
    dest_dir: Path,
    *,
    on_progress: ProgressFn | None = None,
    on_log: LogFn | None = None,
) -> DownloadResult:
    """Download a single YouTube video to `dest_dir` as MP4."""
    import yt_dlp

    log: LogFn = on_log or (lambda _m: None)
    dest_dir.mkdir(parents=True, exist_ok=True)

    def hook(d: dict) -> None:
        status = d.get("status")
        if status == "downloading":
            total = d.get("total_bytes") or d.get("total_bytes_estimate") or 0
            done = d.get("downloaded_bytes") or 0
            frac = (done / total) if total else 0.0
            speed = d.get("speed") or 0
            speed_txt = f"{speed / 1_000_000:.1f} MB/s" if speed else "..."
            if on_progress:
                on_progress(min(frac, 0.99), f"Downloading {frac * 100:.0f}% ({speed_txt})")
        elif status == "finished":
            if on_progress:
                on_progress(1.0, "Download finished, merging streams...")
            log("Download finished; merging audio/video streams.")

    outtmpl = str(dest_dir / "%(id)s.%(ext)s")
    opts = {
        "format": config.YTDLP_FORMAT,
        "outtmpl": outtmpl,
        "merge_output_format": "mp4",
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "noprogress": True,
        "progress_hooks": [hook],
        "logger": _YtdlpLogger(log),
        "retries": 5,
        "fragment_retries": 5,
        "socket_timeout": 30,
        "overwrites": False,
        "continuedl": True,
        "ffmpeg_location": config.FFMPEG_BINARY if "/" in config.FFMPEG_BINARY or "\\" in config.FFMPEG_BINARY else None,
    }
    opts = {k: v for k, v in opts.items() if v is not None}

    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(url, download=True)
    except yt_dlp.utils.DownloadError as exc:
        raise DownloadError(_friendly_download_error(str(exc), url)) from exc

    if info.get("_type") == "playlist":
        entries = [e for e in (info.get("entries") or []) if e]
        if not entries:
            raise DownloadError(f"No playable video found at {url}")
        info = entries[0]

    duration = float(info.get("duration") or 0)
    if duration and duration > config.MAX_VIDEO_SECONDS:
        raise DownloadError(
            f"Video is {duration / 3600:.1f}h long, above the "
            f"{config.MAX_VIDEO_SECONDS / 3600:.1f}h limit "
            "(raise CLIPTOOL_MAX_VIDEO_SECONDS to override)."
        )

    video_path = _resolve_output_path(info, dest_dir)
    if video_path is None:
        raise DownloadError(
            "yt-dlp reported success but the output file could not be located in "
            f"{dest_dir}. Check disk space and permissions."
        )

    return DownloadResult(
        video_path=video_path,
        title=(info.get("title") or slugify(info.get("id", "video"))).strip(),
        duration=duration,
        video_id=str(info.get("id") or video_path.stem),
        url=url,
        width=int(info.get("width") or 0),
        height=int(info.get("height") or 0),
        uploader=str(info.get("uploader") or ""),
    )


def _resolve_output_path(info: dict, dest_dir: Path) -> Path | None:
    """yt-dlp reports the final path in a few different places by version."""
    candidates: list[Path] = []
    requested = info.get("requested_downloads") or []
    for item in requested:
        for key in ("filepath", "_filename", "filename"):
            if item.get(key):
                candidates.append(Path(item[key]))
    for key in ("filepath", "_filename"):
        if info.get(key):
            candidates.append(Path(info[key]))

    video_id = str(info.get("id") or "")
    if video_id:
        candidates.append(dest_dir / f"{video_id}.mp4")
        candidates.extend(sorted(dest_dir.glob(f"{video_id}.*")))

    for candidate in candidates:
        if candidate.exists() and candidate.is_file() and candidate.stat().st_size > 0:
            # Prefer the merged container when a temp stream lingers.
            merged = candidate.with_suffix(".mp4")
            if merged.exists() and merged.stat().st_size > 0:
                return merged
            return candidate
    return None


def _friendly_download_error(message: str, url: str) -> str:
    low = message.lower()
    if "private video" in low:
        return f"{url} is a private video and cannot be downloaded."
    if "members-only" in low or "members only" in low:
        return f"{url} is members-only content."
    if "video unavailable" in low or "not available" in low:
        return f"{url} is unavailable (removed, region-locked, or age-restricted)."
    if "sign in to confirm" in low or "bot" in low and "confirm" in low:
        return (
            f"YouTube asked for sign-in/bot verification for {url}. "
            "Try again later, or pass browser cookies via yt-dlp "
            "(see the Troubleshooting section of the README)."
        )
    if "unsupported url" in low:
        return f"{url} is not a supported YouTube URL."
    if "http error 429" in low:
        return "YouTube rate-limited this machine (HTTP 429). Wait a few minutes and retry."
    if "ffmpeg" in low and "not found" in low:
        return "FFmpeg is required to merge the video and audio streams, but it was not found on PATH."
    return f"Download failed for {url}: {message.strip()[:400]}"
