"""FFmpeg cutting: stream copy (fast) or re-encode (accurate + effects)."""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from .. import config
from ..utils import run_command

LogFn = Callable[[str], None]


@dataclass
class VideoInfo:
    width: int
    height: int
    duration: float
    fps: float = 30.0

    @property
    def is_vertical(self) -> bool:
        return self.height > self.width

    @property
    def aspect(self) -> float:
        return (self.width / self.height) if self.height else 16 / 9


class ClipError(RuntimeError):
    pass


def probe_video(path: Path) -> VideoInfo:
    """Read dimensions/duration with ffprobe (falls back to sane defaults)."""
    args = [
        config.FFPROBE_BINARY, "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", "stream=width,height,avg_frame_rate:format=duration",
        "-of", "json", str(path),
    ]
    try:
        proc = subprocess.run(args, capture_output=True, text=True, timeout=60, stdin=subprocess.DEVNULL)
        data = json.loads(proc.stdout or "{}")
    except (OSError, subprocess.SubprocessError, json.JSONDecodeError) as exc:
        raise ClipError(f"ffprobe could not read {path.name}: {exc}") from exc

    streams = data.get("streams") or [{}]
    stream = streams[0]
    width = int(stream.get("width") or 0)
    height = int(stream.get("height") or 0)
    duration = float((data.get("format") or {}).get("duration") or 0.0)

    fps = 30.0
    rate = stream.get("avg_frame_rate") or "30/1"
    try:
        num, _, den = rate.partition("/")
        if den and float(den) != 0:
            fps = float(num) / float(den)
    except (ValueError, ZeroDivisionError):
        fps = 30.0

    if not width or not height:
        raise ClipError(f"{path.name} has no readable video stream.")
    return VideoInfo(width=width, height=height, duration=duration, fps=fps or 30.0)


def _escape_for_filter(path: Path) -> str:
    """Escape a path for use inside an ffmpeg filter argument (Windows-safe)."""
    text = str(path.resolve()).replace("\\", "/")
    text = text.replace(":", "\\:")
    text = text.replace("'", "\\'")
    return text


def build_filters(
    info: VideoInfo,
    *,
    orientation: str = "auto",
    subtitle_path: Path | None = None,
) -> list[str]:
    """Video filter chain for crop/pad and burned-in subtitles."""
    filters: list[str] = []

    target = orientation
    if target == "auto":
        # Short-form default: vertical, unless the source is already vertical.
        target = "vertical" if not info.is_vertical else "vertical"
    if target == "source":
        target = None  # keep original framing

    if target == "vertical":
        # Center-crop to 9:16 then scale to 1080x1920, padding if too narrow.
        filters.append(
            "crop='min(iw,ih*9/16)':'min(ih,iw*16/9)':'(iw-min(iw,ih*9/16))/2':'(ih-min(ih,iw*16/9))/2'"
        )
        filters.append("scale=1080:1920:force_original_aspect_ratio=decrease")
        filters.append("pad=1080:1920:(ow-iw)/2:(oh-ih)/2:color=black")
    elif target == "horizontal":
        filters.append(
            "crop='min(iw,ih*16/9)':'min(ih,iw*9/16)':'(iw-min(iw,ih*16/9))/2':'(ih-min(ih,iw*9/16))/2'"
        )
        filters.append("scale=1920:1080:force_original_aspect_ratio=decrease")
        filters.append("pad=1920:1080:(ow-iw)/2:(oh-ih)/2:color=black")

    if subtitle_path is not None:
        style = (
            "FontName=Arial,Fontsize=14,PrimaryColour=&H00FFFFFF,"
            "OutlineColour=&H00000000,BorderStyle=1,Outline=2,Shadow=1,"
            "Alignment=2,MarginV=70,MarginL=40,MarginR=40,Bold=1"
        )
        filters.append(f"subtitles='{_escape_for_filter(subtitle_path)}':force_style='{style}'")

    filters.append("setsar=1")
    return filters


def cut_clip(
    source: Path,
    dest: Path,
    *,
    start: float,
    end: float,
    reencode: bool = False,
    orientation: str = "source",
    subtitle_path: Path | None = None,
    video_info: VideoInfo | None = None,
    on_log: LogFn | None = None,
) -> Path:
    """Cut [start, end] out of `source` into `dest`.

    Stream copy is used when no filters are needed and `reencode` is False.
    Any crop/subtitle work forces a re-encode, since filters cannot apply to
    copied streams.
    """
    log = on_log or (lambda _m: None)
    if not source.exists():
        raise ClipError(f"Source video is missing: {source}")

    info = video_info or probe_video(source)
    start = max(0.0, float(start) - config.CLIP_PAD_BEFORE)
    end = float(end) + config.CLIP_PAD_AFTER
    if info.duration:
        end = min(end, info.duration)
    duration = max(0.5, end - start)

    needs_filters = subtitle_path is not None or orientation in {"vertical", "horizontal", "auto"}
    use_copy = not reencode and not needs_filters

    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        dest.unlink()

    if use_copy:
        args = [
            config.FFMPEG_BINARY, "-hide_banner", "-loglevel", "warning", "-y",
            "-ss", f"{start:.3f}", "-i", str(source), "-t", f"{duration:.3f}",
            "-c", "copy", "-avoid_negative_ts", "make_zero",
            "-movflags", "+faststart", str(dest),
        ]
    else:
        filters = build_filters(info, orientation=orientation, subtitle_path=subtitle_path)
        args = [
            config.FFMPEG_BINARY, "-hide_banner", "-loglevel", "warning", "-y",
            # Accurate seek: -ss before -i for speed, -t after for exactness.
            "-ss", f"{start:.3f}", "-i", str(source), "-t", f"{duration:.3f}",
        ]
        if filters:
            args += ["-vf", ",".join(filters)]
        args += [
            "-c:v", "libx264", "-preset", config.FFMPEG_ENCODE_PRESET,
            "-crf", str(config.FFMPEG_CRF), "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "160k", "-ar", "48000",
            "-movflags", "+faststart", str(dest),
        ]

    log(f"ffmpeg {'copy' if use_copy else 'encode'} -> {dest.name} ({duration:.1f}s)")
    try:
        run_command(args, on_line=lambda line: log(f"  ffmpeg: {line}"))
    except RuntimeError as exc:
        if use_copy:
            log(f"Stream copy failed ({exc}); retrying with re-encode.")
            return cut_clip(
                source, dest, start=start, end=end, reencode=True,
                orientation=orientation, subtitle_path=subtitle_path,
                video_info=info, on_log=on_log,
            )
        raise ClipError(str(exc)) from exc

    if not dest.exists() or dest.stat().st_size == 0:
        raise ClipError(f"FFmpeg produced an empty file for {dest.name}.")
    return dest


def make_thumbnail(video: Path, dest: Path, *, at: float = 1.0) -> Path | None:
    """Single JPEG frame used as the poster image in the UI."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    args = [
        config.FFMPEG_BINARY, "-hide_banner", "-loglevel", "error", "-y",
        "-ss", f"{max(0.0, at):.3f}", "-i", str(video),
        "-frames:v", "1", "-q:v", "4", "-vf", "scale=480:-2", str(dest),
    ]
    try:
        subprocess.run(args, capture_output=True, timeout=90, stdin=subprocess.DEVNULL, check=True)
    except (OSError, subprocess.SubprocessError):
        return None
    return dest if dest.exists() and dest.stat().st_size > 0 else None
