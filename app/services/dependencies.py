"""Startup dependency checks.

Everything here is defensive: a missing dependency must produce a friendly,
actionable message in the UI rather than a stack trace at request time.
"""

from __future__ import annotations

import importlib.util
import platform
import subprocess
from dataclasses import dataclass, asdict, field
from typing import Any

from .. import config


@dataclass
class DependencyStatus:
    key: str
    name: str
    ok: bool
    required: bool
    detail: str = ""
    hint: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


_INSTALL_HINTS = {
    "ffmpeg": {
        "Windows": "winget install Gyan.FFmpeg   (or: choco install ffmpeg), then reopen the terminal",
        "Darwin": "brew install ffmpeg",
        "Linux": "sudo apt install ffmpeg   (Fedora: sudo dnf install ffmpeg)",
    },
    "ollama": {
        "Windows": "Download the installer from https://ollama.com/download, then run: ollama pull llama3.2",
        "Darwin": "brew install ollama && ollama serve, then: ollama pull llama3.2",
        "Linux": "curl -fsSL https://ollama.com/install.sh | sh, then: ollama pull llama3.2",
    },
}


def _hint(tool: str) -> str:
    return _INSTALL_HINTS.get(tool, {}).get(platform.system(), "See the README for install steps.")


def _binary_version(binary: str) -> str | None:
    """Return the first line of `binary -version`, or None if unusable."""
    from ..utils import which

    if which(binary) is None:
        return None
    for flag in ("-version", "--version"):
        try:
            proc = subprocess.run(
                [binary, flag],
                capture_output=True,
                text=True,
                timeout=20,
                stdin=subprocess.DEVNULL,
            )
        except (OSError, subprocess.SubprocessError):
            continue
        if proc.returncode == 0:
            out = (proc.stdout or proc.stderr).strip().splitlines()
            if out:
                return out[0][:120]
    return None


def check_python_package(key: str, module: str, name: str, hint: str, required: bool = True) -> DependencyStatus:
    spec = None
    try:
        spec = importlib.util.find_spec(module)
    except (ImportError, ValueError):
        spec = None
    if spec is None:
        return DependencyStatus(key, name, False, required, "Not installed", hint)
    version = ""
    try:
        from importlib.metadata import PackageNotFoundError, version as pkg_version

        try:
            version = pkg_version(name.split()[0].lower())
        except PackageNotFoundError:
            version = ""
    except Exception:
        version = ""
    return DependencyStatus(key, name, True, required, f"v{version}" if version else "installed", hint)


def check_ffmpeg() -> DependencyStatus:
    version = _binary_version(config.FFMPEG_BINARY)
    if version is None:
        return DependencyStatus(
            "ffmpeg", "FFmpeg", False, True,
            f"'{config.FFMPEG_BINARY}' not found on PATH", _hint("ffmpeg"),
        )
    return DependencyStatus("ffmpeg", "FFmpeg", True, True, version, _hint("ffmpeg"))


def check_ffprobe() -> DependencyStatus:
    version = _binary_version(config.FFPROBE_BINARY)
    if version is None:
        return DependencyStatus(
            "ffprobe", "FFprobe", False, True,
            f"'{config.FFPROBE_BINARY}' not found on PATH (ships with FFmpeg)", _hint("ffmpeg"),
        )
    return DependencyStatus("ffprobe", "FFprobe", True, True, version, _hint("ffmpeg"))


def check_ytdlp() -> DependencyStatus:
    hint = "pip install -U yt-dlp"
    try:
        import yt_dlp  # noqa: F401
    except Exception:
        return DependencyStatus("yt_dlp", "yt-dlp", False, True, "Not installed", hint)

    # Recent yt-dlp releases dropped the top-level __version__ attribute.
    version = getattr(yt_dlp, "__version__", "")
    if not version:
        try:
            from yt_dlp.version import __version__ as version  # type: ignore
        except Exception:
            version = ""
    if not version:
        try:
            from importlib.metadata import version as pkg_version

            version = pkg_version("yt-dlp")
        except Exception:
            version = "unknown"
    return DependencyStatus("yt_dlp", "yt-dlp", True, True, f"v{version}", hint)


def check_whisper() -> DependencyStatus:
    hint = "pip install faster-whisper   (fastest CPU option, no PyTorch needed)"
    try:
        import faster_whisper  # noqa: F401  # presence probe only
    except Exception:
        return DependencyStatus(
            "whisper", "faster-whisper", False, True, "Not installed", hint,
            {"model": config.WHISPER_MODEL},
        )
    return DependencyStatus(
        "whisper", "faster-whisper", True, True,
        f"ready (model: {config.WHISPER_MODEL})", hint, {"model": config.WHISPER_MODEL},
    )


def check_ollama(timeout: int = 5) -> DependencyStatus:
    """Ollama is optional — without it we fall back to heuristic scoring."""
    import json
    import urllib.error
    import urllib.request

    hint = _hint("ollama")
    url = f"{config.OLLAMA_HOST}/api/tags"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except urllib.error.URLError as exc:
        return DependencyStatus(
            "ollama", "Ollama (local LLM)", False, False,
            f"Not reachable at {config.OLLAMA_HOST} ({getattr(exc, 'reason', exc)}). "
            "Clip detection will use the built-in heuristic scorer.",
            hint, {"models": []},
        )
    except Exception as exc:  # pragma: no cover - defensive
        return DependencyStatus(
            "ollama", "Ollama (local LLM)", False, False, f"Unexpected error: {exc}", hint, {"models": []}
        )

    models = [m.get("name", "") for m in payload.get("models", []) if m.get("name")]
    base_names = {m.split(":")[0] for m in models}
    wanted = config.OLLAMA_MODEL
    have_wanted = wanted in models or wanted.split(":")[0] in base_names
    if not models:
        return DependencyStatus(
            "ollama", "Ollama (local LLM)", False, False,
            f"Running, but no models installed. Run: ollama pull {wanted}",
            f"ollama pull {wanted}", {"models": []},
        )
    if not have_wanted:
        return DependencyStatus(
            "ollama", "Ollama (local LLM)", False, False,
            f"Running, but model '{wanted}' is missing. Installed: {', '.join(models[:6])}. "
            f"Run: ollama pull {wanted}",
            f"ollama pull {wanted}", {"models": models},
        )
    return DependencyStatus(
        "ollama", "Ollama (local LLM)", True, False,
        f"{config.OLLAMA_HOST} — model '{wanted}' ready", hint, {"models": models},
    )


def run_all_checks(include_ollama: bool = True) -> dict[str, Any]:
    checks = [
        check_ffmpeg(),
        check_ffprobe(),
        check_ytdlp(),
        check_whisper(),
        check_python_package("fastapi", "fastapi", "FastAPI", "pip install fastapi"),
        check_python_package("uvicorn", "uvicorn", "Uvicorn", "pip install 'uvicorn[standard]'"),
    ]
    if include_ollama:
        checks.append(check_ollama())

    required_missing = [c for c in checks if c.required and not c.ok]
    optional_missing = [c for c in checks if not c.required and not c.ok]
    return {
        "ok": not required_missing,
        "checks": [c.to_dict() for c in checks],
        "required_missing": [c.name for c in required_missing],
        "optional_missing": [c.name for c in optional_missing],
        "platform": f"{platform.system()} {platform.release()}",
        "python": platform.python_version(),
    }


def format_report(report: dict[str, Any]) -> str:
    """Human-readable console version used at startup."""
    lines = [
        "",
        "  Clip-tool — dependency check",
        f"  {report['platform']} · Python {report['python']}",
        "  " + "-" * 62,
    ]
    for check in report["checks"]:
        if check["ok"]:
            mark = "[ ok ]"
        else:
            mark = "[FAIL]" if check["required"] else "[warn]"
        lines.append(f"  {mark} {check['name']:<22} {check['detail']}")
        if not check["ok"] and check["hint"]:
            lines.append(f"         -> {check['hint']}")
    lines.append("  " + "-" * 62)
    if report["ok"]:
        lines.append("  All required dependencies found. Starting server...")
    else:
        lines.append("  Missing required: " + ", ".join(report["required_missing"]))
        lines.append("  Fix the items above, then restart. (The UI will also show this.)")
    lines.append("")
    return "\n".join(lines)
