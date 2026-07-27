"""In-memory job registry: state, progress, logs, cancellation."""

from __future__ import annotations

import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from .. import config

STAGES = ["queued", "downloading", "transcribing", "analyzing", "clipping", "done"]
STAGE_LABELS = {
    "queued": "Queued",
    "downloading": "Downloading",
    "transcribing": "Transcribing",
    "analyzing": "Analyzing",
    "clipping": "Clipping",
    "done": "Done",
    "error": "Failed",
    "cancelled": "Cancelled",
}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass
class VideoState:
    index: int
    url: str
    title: str = ""
    status: str = "queued"  # queued|running|done|error|cancelled
    stage: str = "queued"
    stage_progress: float = 0.0
    message: str = "Waiting..."
    error: str = ""
    duration: float = 0.0
    folder: str = ""
    clips: list[dict] = field(default_factory=list)
    metadata_json: str = ""
    metadata_csv: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "url": self.url,
            "title": self.title or self.url,
            "status": self.status,
            "stage": self.stage,
            "stage_label": STAGE_LABELS.get(self.stage, self.stage.title()),
            "stage_progress": round(self.stage_progress, 4),
            "message": self.message,
            "error": self.error,
            "duration": self.duration,
            "folder": self.folder,
            "clips": self.clips,
            "metadata_json": self.metadata_json,
            "metadata_csv": self.metadata_csv,
        }


@dataclass
class Job:
    id: str
    urls: list[str]
    options: dict[str, Any]
    status: str = "queued"  # queued|running|done|error|cancelled
    created_at: str = field(default_factory=_now)
    finished_at: str = ""
    error: str = ""
    videos: list[VideoState] = field(default_factory=list)
    logs: deque = field(default_factory=lambda: deque(maxlen=config.MAX_LOG_LINES))
    cancel_event: threading.Event = field(default_factory=threading.Event)
    _lock: threading.Lock = field(default_factory=threading.Lock)
    _log_seq: int = 0

    # -- logging ----------------------------------------------------------
    def log(self, message: str, level: str = "info") -> None:
        with self._lock:
            self._log_seq += 1
            entry = {
                "seq": self._log_seq,
                "time": time.strftime("%H:%M:%S"),
                "level": level,
                "message": str(message)[:2000],
            }
            self.logs.append(entry)

    def logs_since(self, seq: int) -> list[dict]:
        with self._lock:
            return [entry for entry in self.logs if entry["seq"] > seq]

    # -- lifecycle --------------------------------------------------------
    @property
    def cancelled(self) -> bool:
        return self.cancel_event.is_set()

    def cancel(self) -> None:
        self.cancel_event.set()
        self.log("Cancellation requested; finishing the current step then stopping.", "warn")

    @property
    def overall_progress(self) -> float:
        """Weighted progress across all videos and stages."""
        if not self.videos:
            return 0.0
        weights = {"downloading": 0.25, "transcribing": 0.4, "analyzing": 0.15, "clipping": 0.2}
        order = ["downloading", "transcribing", "analyzing", "clipping"]
        total = 0.0
        for video in self.videos:
            if video.status in {"done", "error", "cancelled"}:
                total += 1.0
                continue
            if video.stage not in order:
                # queued (not started yet) contributes nothing.
                continue
            done = 0.0
            for stage in order:
                if stage == video.stage:
                    done += weights[stage] * max(0.0, min(video.stage_progress, 1.0))
                    break
                done += weights[stage]
            total += done
        return round(total / len(self.videos), 4)

    @property
    def clip_count(self) -> int:
        return sum(len(v.clips) for v in self.videos)

    def to_dict(self, *, include_logs: bool = False, log_since: int = 0) -> dict[str, Any]:
        data = {
            "id": self.id,
            "status": self.status,
            "created_at": self.created_at,
            "finished_at": self.finished_at,
            "error": self.error,
            "options": self.options,
            "progress": self.overall_progress,
            "clip_count": self.clip_count,
            "videos": [v.to_dict() for v in self.videos],
            "log_seq": self._log_seq,
        }
        if include_logs:
            data["logs"] = self.logs_since(log_since)
        return data


class JobRegistry:
    """Thread-safe job store. Bounded so long sessions do not leak memory."""

    def __init__(self, max_jobs: int = 50):
        self._jobs: dict[str, Job] = {}
        self._order: deque = deque()
        self._lock = threading.Lock()
        self._max_jobs = max_jobs

    def create(self, urls: list[str], options: dict[str, Any]) -> Job:
        job = Job(id=uuid.uuid4().hex[:12], urls=list(urls), options=dict(options))
        job.videos = [VideoState(index=i, url=url) for i, url in enumerate(urls)]
        with self._lock:
            self._jobs[job.id] = job
            self._order.append(job.id)
            while len(self._order) > self._max_jobs:
                stale = self._order.popleft()
                self._jobs.pop(stale, None)
        job.log(f"Job created with {len(urls)} video(s).")
        return job

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            return self._jobs.get(job_id)

    def list(self) -> list[Job]:
        with self._lock:
            return [self._jobs[i] for i in reversed(self._order) if i in self._jobs]


registry = JobRegistry()
