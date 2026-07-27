"""End-to-end orchestration: download -> transcribe -> analyze -> clip -> export."""

from __future__ import annotations

import csv
import json
import shutil
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .. import config
from ..utils import format_timestamp, slugify, unique_dir
from . import analyzer, clipper, downloader, transcriber
from .jobs import Job, VideoState, registry

# One video at a time: Whisper and ffmpeg are already CPU-hungry, and running
# jobs in parallel on a laptop makes everything slower, not faster.
_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="cliptool")
_active_lock = threading.Lock()


class CancelledError(RuntimeError):
    pass


def submit(job: Job) -> None:
    """Queue a job for background processing."""
    _executor.submit(_run_job_safe, job.id)


def _run_job_safe(job_id: str) -> None:
    job = registry.get(job_id)
    if job is None:
        return
    try:
        _run_job(job)
    except Exception as exc:  # pragma: no cover - safety net
        job.status = "error"
        job.error = str(exc)
        job.log(f"Job crashed: {exc}", "error")
        import traceback

        job.log(traceback.format_exc()[:4000], "error")


def _run_job(job: Job) -> None:
    job.status = "running"
    job.log("Starting pipeline.")
    opts = job.options

    for video in job.videos:
        if job.cancelled:
            video.status = "cancelled"
            video.stage = "cancelled"
            video.message = "Cancelled before start"
            continue
        try:
            _process_video(job, video, opts)
        except CancelledError:
            video.status = "cancelled"
            video.stage = "cancelled"
            video.message = "Cancelled"
            job.log(f"[{video.index + 1}] Cancelled.", "warn")
        except Exception as exc:
            video.status = "error"
            video.stage = "error"
            video.error = str(exc)
            video.message = str(exc)[:200]
            job.log(f"[{video.index + 1}] Failed: {exc}", "error")

    if job.cancelled and any(v.status == "cancelled" for v in job.videos):
        job.status = "cancelled"
    elif all(v.status == "error" for v in job.videos):
        job.status = "error"
        job.error = "Every video failed. See the log panel for details."
    else:
        job.status = "done"

    from .jobs import _now

    job.finished_at = _now()
    job.log(f"Job finished with status '{job.status}' — {job.clip_count} clip(s) created.")


def _process_video(job: Job, video: VideoState, opts: dict) -> None:
    def check_cancel() -> None:
        if job.cancelled:
            raise CancelledError()

    prefix = f"[{video.index + 1}/{len(job.videos)}]"

    def log(message: str, level: str = "info") -> None:
        job.log(f"{prefix} {message}", level)

    def set_stage(stage: str, progress: float, message: str) -> None:
        video.stage = stage
        video.stage_progress = max(0.0, min(progress, 1.0))
        video.message = message

    video.status = "running"
    check_cancel()

    # ---- 1. Download ------------------------------------------------------
    set_stage("downloading", 0.0, "Fetching video info...")
    log(f"Downloading {video.url}")
    result = downloader.download_video(
        video.url,
        config.DOWNLOAD_DIR,
        on_progress=lambda frac, msg: set_stage("downloading", frac, msg),
        on_log=lambda m: log(m),
    )
    video.title = result.title
    video.duration = result.duration
    log(f"Downloaded '{result.title}' ({format_timestamp(result.duration)})")
    check_cancel()

    out_dir = unique_dir(config.OUTPUT_DIR, slugify(result.title, fallback=result.video_id))
    video.folder = out_dir.name
    set_stage("downloading", 1.0, "Download complete")

    # ---- 2. Transcribe ----------------------------------------------------
    set_stage("transcribing", 0.0, "Loading Whisper model...")
    transcript = transcriber.transcribe(
        result.video_path,
        model_name=opts.get("whisper_model") or None,
        duration_hint=result.duration,
        cache_path=config.CACHE_DIR / "transcripts" / f"{result.video_id}-{opts.get('whisper_model') or config.WHISPER_MODEL}.json",
        on_progress=lambda frac, msg: set_stage("transcribing", frac, msg),
        on_log=lambda m: log(m),
    )
    (out_dir / "transcript.json").write_text(
        json.dumps(transcript.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    transcriber.write_srt(transcript.segments, out_dir / "transcript.srt")
    set_stage("transcribing", 1.0, f"{len(transcript.segments)} segments transcribed")
    check_cancel()

    # ---- 3. Analyze -------------------------------------------------------
    num_clips = int(opts.get("clips_per_video") or 3)
    set_stage("analyzing", 0.1, "Finding the best moments...")
    candidates = analyzer.find_clips(
        transcript,
        num_clips=num_clips,
        mode=opts.get("mode", "viral"),
        custom_prompt=opts.get("custom_prompt", ""),
        video_title=result.title,
        use_llm=bool(opts.get("use_llm", True)),
        on_log=lambda m: log(m),
    )
    set_stage("analyzing", 0.7, f"{len(candidates)} moment(s) selected")
    if opts.get("use_llm", True):
        analyzer.generate_titles(
            candidates, mode=opts.get("mode", "viral"), video_title=result.title, on_log=lambda m: log(m)
        )
    set_stage("analyzing", 1.0, f"{len(candidates)} moment(s) selected")
    for cand in candidates:
        log(f"  {format_timestamp(cand.start)}-{format_timestamp(cand.end)}  {cand.title}")
    check_cancel()

    # ---- 4. Clip ----------------------------------------------------------
    info = clipper.probe_video(result.video_path)
    orientation = _resolve_orientation(opts.get("orientation", "auto"), info)
    burn_subs = bool(opts.get("burn_subtitles", False))
    reencode = bool(opts.get("reencode", False)) or burn_subs or orientation != "source"
    log(
        f"Clipping {len(candidates)} segment(s): orientation={orientation}, "
        f"subtitles={'on' if burn_subs else 'off'}, mode={'re-encode' if reencode else 'stream copy'}"
    )

    clips_meta: list[dict] = []
    subs_dir = out_dir / ".subs"
    for i, cand in enumerate(candidates, start=1):
        check_cancel()
        set_stage("clipping", (i - 1) / max(len(candidates), 1), f"Rendering clip {i}/{len(candidates)}...")
        name = f"clip_{i:02d}"
        dest = out_dir / f"{name}.mp4"

        subtitle_path = None
        if burn_subs:
            segs = transcript.slice(cand.start - config.CLIP_PAD_BEFORE, cand.end + config.CLIP_PAD_AFTER)
            if segs:
                subtitle_path = transcriber.write_srt(
                    segs, subs_dir / f"{name}.srt", offset=max(0.0, cand.start - config.CLIP_PAD_BEFORE)
                )

        clipper.cut_clip(
            result.video_path,
            dest,
            start=cand.start,
            end=cand.end,
            reencode=reencode,
            orientation=orientation,
            subtitle_path=subtitle_path,
            video_info=info,
            on_log=lambda m: log(m),
        )
        thumb = clipper.make_thumbnail(dest, out_dir / f"{name}.jpg", at=min(1.0, cand.duration / 3))

        meta = cand.to_dict()
        meta.update(
            {
                "clip_index": i,
                "filename": dest.name,
                "folder": out_dir.name,
                "video_title": result.title,
                "video_url": result.url,
                "size_bytes": dest.stat().st_size,
                "thumbnail": thumb.name if thumb else "",
                "subtitles_burned": bool(subtitle_path),
                "orientation": orientation,
            }
        )
        clips_meta.append(meta)
        video.clips = list(clips_meta)
        set_stage("clipping", i / max(len(candidates), 1), f"Clip {i}/{len(candidates)} ready")
        log(f"  -> {dest.name} ({meta['size_bytes'] / 1_000_000:.1f} MB) — {cand.title}")

    if subs_dir.exists() and not any(subs_dir.iterdir()):
        subs_dir.rmdir()

    # ---- 5. Export metadata ----------------------------------------------
    _write_metadata(out_dir, result, clips_meta, opts)
    video.metadata_json = "metadata.json"
    video.metadata_csv = "metadata.csv"

    if not config.KEEP_SOURCE_VIDEO:
        try:
            result.video_path.unlink(missing_ok=True)
            log("Removed the downloaded source file (KEEP_SOURCE_VIDEO=0).")
        except OSError:
            pass

    video.status = "done"
    set_stage("done", 1.0, f"{len(clips_meta)} clip(s) ready")
    log(f"Done — {len(clips_meta)} clip(s) in output/{out_dir.name}/")


def _resolve_orientation(requested: str, info: clipper.VideoInfo) -> str:
    """auto = vertical 9:16 for short-form, unless the source is already vertical."""
    if requested in {"vertical", "horizontal", "source"}:
        return requested
    if info.is_vertical:
        return "source"  # already 9:16 — no need to crop
    return "vertical"


def _write_metadata(out_dir: Path, result: downloader.DownloadResult, clips: list[dict], opts: dict) -> None:
    payload = {
        "video": {
            "title": result.title,
            "url": result.url,
            "video_id": result.video_id,
            "duration": result.duration,
            "duration_hms": format_timestamp(result.duration),
            "uploader": result.uploader,
        },
        "options": opts,
        "clip_count": len(clips),
        "clips": clips,
    }
    (out_dir / "metadata.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    fields = [
        "clip_index", "filename", "start_hms", "end_hms", "start", "end",
        "duration", "title", "caption", "reason", "score", "source",
        "orientation", "subtitles_burned", "transcript_snippet",
    ]
    with (out_dir / "metadata.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for clip in clips:
            writer.writerow(clip)


def build_zip(folder: Path, zip_path: Path) -> Path:
    """Zip every mp4 + metadata file in a results folder."""
    import zipfile

    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
        for path in sorted(folder.rglob("*")):
            if path.is_dir() or path.name.startswith("."):
                continue
            if path.suffix.lower() in {".mp4", ".json", ".csv", ".srt", ".jpg"}:
                archive.write(path, arcname=str(path.relative_to(folder)))
    return zip_path


def build_job_zip(job: Job, zip_path: Path) -> Path:
    import zipfile

    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
        for video in job.videos:
            if not video.folder:
                continue
            folder = config.OUTPUT_DIR / video.folder
            if not folder.exists():
                continue
            for path in sorted(folder.rglob("*")):
                if path.is_dir() or path.name.startswith("."):
                    continue
                if path.suffix.lower() in {".mp4", ".json", ".csv", ".srt", ".jpg"}:
                    archive.write(path, arcname=str(Path(video.folder) / path.relative_to(folder)))
    return zip_path


def clear_downloads() -> int:
    """Delete cached source downloads; returns bytes freed."""
    freed = 0
    for path in config.DOWNLOAD_DIR.glob("*"):
        try:
            if path.is_file():
                freed += path.stat().st_size
                path.unlink()
            elif path.is_dir():
                freed += sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
                shutil.rmtree(path, ignore_errors=True)
        except OSError:
            continue
    return freed
