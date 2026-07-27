"""FastAPI application: REST API + static single-page UI.

Why FastAPI over Gradio/Streamlit: this workflow needs long-running background
jobs, granular per-stage progress, in-browser video playback of files on disk,
range-request downloads and a ZIP endpoint. Gradio/Streamlit fight you on all
of those; FastAPI gives them for free and still serves a single-file frontend.
"""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
import mimetypes
import time
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from . import config
from .services import analyzer, dependencies, pipeline
from .services.jobs import registry
from .utils import dedupe_preserving_order, is_probable_youtube_url

_startup_report: dict[str, Any] = {}


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Run the dependency check once at startup so the UI has it ready."""
    global _startup_report
    _startup_report = dependencies.run_all_checks()
    yield


app = FastAPI(
    title="Clip-tool",
    description="Local YouTube clipping pipeline",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost", "http://127.0.0.1", f"http://{config.HOST}:{config.PORT}"],
    allow_origin_regex=r"http://(localhost|127\.0\.0\.1)(:\d+)?",
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

class JobRequest(BaseModel):
    urls: list[str] = Field(..., description="YouTube URLs, 1-10")
    clips_per_video: int = Field(3, ge=1, le=config.MAX_CLIPS_PER_VIDEO)
    mode: str = Field("viral", description="viral | insights | custom")
    custom_prompt: str = Field("", max_length=1000)
    burn_subtitles: bool = False
    orientation: str = Field("auto", description="auto | vertical | horizontal | source")
    reencode: bool = False
    use_llm: bool = True
    whisper_model: str = Field("", description="Override the configured Whisper model")

    @field_validator("urls")
    @classmethod
    def _check_urls(cls, value: list[str]) -> list[str]:
        cleaned = dedupe_preserving_order(value)
        if not cleaned:
            raise ValueError("Provide at least one YouTube URL.")
        if len(cleaned) > config.MAX_URLS_PER_JOB:
            raise ValueError(f"At most {config.MAX_URLS_PER_JOB} URLs per job (got {len(cleaned)}).")
        bad = [u for u in cleaned if not is_probable_youtube_url(u)]
        if bad:
            raise ValueError(f"These do not look like YouTube URLs: {', '.join(bad[:3])}")
        return cleaned

    @field_validator("mode")
    @classmethod
    def _check_mode(cls, value: str) -> str:
        if value not in analyzer.MODES:
            raise ValueError(f"Unknown mode '{value}'. Use one of: {', '.join(analyzer.MODES)}")
        return value

    @field_validator("orientation")
    @classmethod
    def _check_orientation(cls, value: str) -> str:
        allowed = {"auto", "vertical", "horizontal", "source"}
        if value not in allowed:
            raise ValueError(f"orientation must be one of {sorted(allowed)}")
        return value


# ---------------------------------------------------------------------------
# Meta endpoints
# ---------------------------------------------------------------------------

@app.get("/api/health")
def health() -> dict:
    return {"status": "ok", "version": app.version}


@app.get("/api/dependencies")
def get_dependencies(refresh: bool = Query(False)) -> dict:
    global _startup_report
    if refresh or not _startup_report:
        _startup_report = dependencies.run_all_checks()
    return _startup_report


@app.get("/api/config")
def get_config() -> dict:
    return {
        "max_urls": config.MAX_URLS_PER_JOB,
        "max_clips": config.MAX_CLIPS_PER_VIDEO,
        "modes": analyzer.available_modes(),
        "whisper_model": config.WHISPER_MODEL,
        "whisper_models": ["tiny", "base", "small", "medium", "large-v3"],
        "ollama_model": config.OLLAMA_MODEL,
        "min_clip_seconds": config.MIN_CLIP_SECONDS,
        "max_clip_seconds": config.MAX_CLIP_SECONDS,
        "output_dir": str(config.OUTPUT_DIR),
    }


# ---------------------------------------------------------------------------
# Jobs
# ---------------------------------------------------------------------------

@app.post("/api/jobs")
def create_job(request: JobRequest) -> dict:
    report = dependencies.run_all_checks(include_ollama=False)
    if not report["ok"]:
        raise HTTPException(
            status_code=503,
            detail=f"Missing required dependencies: {', '.join(report['required_missing'])}. "
            "Open the Setup panel for install instructions.",
        )
    if request.mode == "custom" and not request.custom_prompt.strip():
        raise HTTPException(status_code=422, detail="Custom mode needs a prompt describing the clips you want.")

    options = request.model_dump()
    urls = options.pop("urls")
    job = registry.create(urls, options)
    job.log(
        f"Mode: {request.mode} · {request.clips_per_video} clip(s)/video · "
        f"subtitles={'on' if request.burn_subtitles else 'off'} · orientation={request.orientation}"
    )
    pipeline.submit(job)
    return job.to_dict()


@app.get("/api/jobs")
def list_jobs() -> dict:
    return {
        "jobs": [
            {
                "id": j.id,
                "status": j.status,
                "created_at": j.created_at,
                "progress": j.overall_progress,
                "clip_count": j.clip_count,
                "video_count": len(j.videos),
            }
            for j in registry.list()
        ]
    }


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str, log_since: int = Query(0, ge=0)) -> dict:
    job = registry.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found (the server may have restarted).")
    return job.to_dict(include_logs=True, log_since=log_since)


@app.post("/api/jobs/{job_id}/cancel")
def cancel_job(job_id: str) -> dict:
    job = registry.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found.")
    if job.status in {"done", "error", "cancelled"}:
        return {"status": job.status, "message": "Job already finished."}
    job.cancel()
    return {"status": "cancelling", "message": "Stopping after the current step."}


# ---------------------------------------------------------------------------
# Files
# ---------------------------------------------------------------------------

def _safe_output_path(*parts: str) -> Path:
    """Resolve a path inside OUTPUT_DIR, blocking traversal."""
    candidate = (config.OUTPUT_DIR / Path(*parts)).resolve()
    try:
        candidate.relative_to(config.OUTPUT_DIR)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid path.")
    if not candidate.exists():
        raise HTTPException(status_code=404, detail=f"File not found: {'/'.join(parts)}")
    return candidate


@app.get("/api/files/{folder}/{filename}")
def get_file(folder: str, filename: str, download: bool = Query(False)):
    """Serve a clip/thumbnail/metadata file. FileResponse handles range requests."""
    path = _safe_output_path(folder, filename)
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Not a file.")
    media_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    return FileResponse(
        path,
        media_type=media_type,
        filename=f"{folder}_{filename}" if download else None,
        headers={"Cache-Control": "no-cache"},
    )


@app.get("/api/download/folder/{folder}")
def download_folder(folder: str):
    """ZIP of one video's clips."""
    path = _safe_output_path(folder)
    if not path.is_dir():
        raise HTTPException(status_code=404, detail="Folder not found.")
    zip_path = config.CACHE_DIR / "zips" / f"{folder}-{int(time.time())}.zip"
    pipeline.build_zip(path, zip_path)
    return FileResponse(zip_path, media_type="application/zip", filename=f"{folder}.zip")


@app.get("/api/download/job/{job_id}")
def download_job(job_id: str):
    """ZIP of every clip in a job."""
    job = registry.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found.")
    if job.clip_count == 0:
        raise HTTPException(status_code=404, detail="This job has no clips yet.")
    zip_path = config.CACHE_DIR / "zips" / f"job-{job_id}-{int(time.time())}.zip"
    pipeline.build_job_zip(job, zip_path)
    return FileResponse(zip_path, media_type="application/zip", filename=f"clips-{job_id}.zip")


@app.get("/api/library")
def library() -> dict:
    """Everything previously rendered into output/, newest first."""
    items = []
    for folder in sorted(
        (p for p in config.OUTPUT_DIR.iterdir() if p.is_dir()),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    ):
        meta_file = folder / "metadata.json"
        clips: list[dict] = []
        title = folder.name
        if meta_file.exists():
            try:
                data = json.loads(meta_file.read_text(encoding="utf-8"))
                clips = data.get("clips", [])
                title = (data.get("video") or {}).get("title") or folder.name
            except (json.JSONDecodeError, OSError):
                clips = []
        if not clips:
            clips = [
                {"filename": f.name, "title": f.stem, "clip_index": i + 1}
                for i, f in enumerate(sorted(folder.glob("clip_*.mp4")))
            ]
        if not clips:
            continue
        items.append(
            {
                "folder": folder.name,
                "title": title,
                "clip_count": len(clips),
                "clips": clips,
                "modified": folder.stat().st_mtime,
            }
        )
    return {"items": items}


@app.delete("/api/library/{folder}")
def delete_folder(folder: str) -> dict:
    import shutil

    path = _safe_output_path(folder)
    if not path.is_dir():
        raise HTTPException(status_code=404, detail="Folder not found.")
    shutil.rmtree(path, ignore_errors=True)
    return {"status": "deleted", "folder": folder}


@app.post("/api/maintenance/clear-downloads")
def clear_downloads() -> dict:
    freed = pipeline.clear_downloads()
    return {"status": "ok", "freed_bytes": freed, "freed_human": f"{freed / 1_000_000:.1f} MB"}


# ---------------------------------------------------------------------------
# Frontend
# ---------------------------------------------------------------------------

app.mount("/static", StaticFiles(directory=str(config.STATIC_DIR)), name="static")


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    index_file = config.STATIC_DIR / "index.html"
    if not index_file.exists():  # pragma: no cover
        return HTMLResponse("<h1>UI files are missing</h1>", status_code=500)
    return HTMLResponse(index_file.read_text(encoding="utf-8"))


@app.exception_handler(ValueError)
def _value_error_handler(_request, exc: ValueError) -> JSONResponse:  # pragma: no cover
    return JSONResponse(status_code=422, content={"detail": str(exc)})


__all__ = ["app"]
