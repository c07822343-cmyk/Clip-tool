"""API tests using FastAPI's TestClient (no network, no ffmpeg needed)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

fastapi_testclient = pytest.importorskip("fastapi.testclient")

from app import config  # noqa: E402
from app.main import app  # noqa: E402


@pytest.fixture()
def client():
    with fastapi_testclient.TestClient(app) as test_client:
        yield test_client


def test_health(client):
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_index_serves_ui(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "Clip-tool" in response.text


def test_config_endpoint(client):
    data = client.get("/api/config").json()
    assert data["max_clips"] == config.MAX_CLIPS_PER_VIDEO
    assert {m["id"] for m in data["modes"]} == {"viral", "insights", "custom"}


def test_dependencies_endpoint(client):
    data = client.get("/api/dependencies").json()
    assert "checks" in data and isinstance(data["checks"], list)
    assert {"ffmpeg", "yt_dlp", "whisper"} <= {c["key"] for c in data["checks"]}


def test_rejects_non_youtube_urls(client):
    response = client.post("/api/jobs", json={"urls": ["https://vimeo.com/1"], "clips_per_video": 2})
    assert response.status_code == 422


def test_rejects_empty_urls(client):
    assert client.post("/api/jobs", json={"urls": []}).status_code == 422


def test_rejects_too_many_urls(client):
    urls = [f"https://youtu.be/vid{i}" for i in range(config.MAX_URLS_PER_JOB + 3)]
    assert client.post("/api/jobs", json={"urls": urls}).status_code == 422


def test_rejects_out_of_range_clip_count(client):
    response = client.post(
        "/api/jobs", json={"urls": ["https://youtu.be/a"], "clips_per_video": 99}
    )
    assert response.status_code == 422


def test_rejects_unknown_mode(client):
    response = client.post(
        "/api/jobs", json={"urls": ["https://youtu.be/a"], "mode": "nonsense"}
    )
    assert response.status_code == 422


def test_missing_job_returns_404(client):
    assert client.get("/api/jobs/deadbeef").status_code == 404
    assert client.post("/api/jobs/deadbeef/cancel").status_code == 404


def test_path_traversal_is_blocked(client):
    response = client.get("/api/files/..%2f..%2fetc/passwd")
    assert response.status_code in (400, 404)
    response = client.get("/api/download/folder/..")
    assert response.status_code in (400, 404)


def test_library_endpoint_shape(client):
    data = client.get("/api/library").json()
    assert isinstance(data.get("items"), list)
