# ✂️ Clip-tool

**Turn YouTube videos into short-form clips — 100% locally, 100% free.**

Paste 1–10 YouTube URLs, pick how many clips you want per video, and Clip-tool
downloads each video, transcribes it with Whisper, finds the most interesting
moments with a local LLM, and cuts them with FFmpeg — all on your machine.
No API keys, no cloud, no subscriptions, no data leaving your computer.

```
YouTube URL  →  yt-dlp  →  Whisper  →  local LLM  →  FFmpeg  →  clip_01.mp4
                download   transcribe   find moments   cut       + title + metadata
```

---

## Features

| | |
|---|---|
| 🎬 **Batch input** | 1–10 YouTube URLs at a time, 1–10 clips per video |
| 🗣️ **Local transcription** | faster-whisper (CTranslate2) — no PyTorch, runs on CPU |
| 🧠 **Three clip modes** | 🔥 Viral moments · 📚 Key insights · 🎯 Custom prompt |
| 🤖 **Local LLM** | Ollama (Llama 3.2 / Mistral) picks moments and writes captions |
| 🛟 **Never blocks** | If Ollama is missing, a built-in heuristic scorer takes over |
| ✂️ **Fast cutting** | FFmpeg stream copy, or re-encode for frame-exact cuts |
| 📱 **Auto 9:16** | Detects and crops vertical for shorts, or keeps 16:9 |
| 💬 **Subtitle burn-in** | Optional captions rendered from the transcript |
| 📊 **Metadata export** | `metadata.json` + `metadata.csv` per video |
| 🌗 **Modern UI** | Dark/light, live progress, in-browser preview, ZIP download |
| 🩺 **First-run checks** | Every dependency verified at startup with fix instructions |

---

## Quick start

```bash
# 1. Get the code
git clone <this-repo> && cd Clip-tool

# 2. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate        # macOS / Linux
.venv\Scripts\activate           # Windows (PowerShell / CMD)

# 3. Install Python dependencies
pip install -r requirements.txt

# 4. Install FFmpeg  (see the per-OS table below)

# 5. Install Ollama + a model  (optional but recommended)
ollama pull llama3.2

# 6. Run
python run.py
```

Your browser opens at **http://127.0.0.1:8000**. That's it.

> First run downloads the Whisper model (~500 MB for `small`) once, then it is
> cached in `.cache/whisper/` and works fully offline afterwards.

---

## System dependencies

### FFmpeg (required)

FFmpeg does the cutting; `ffprobe` ships with it and is also required.

| OS | Command |
|---|---|
| **Windows** | `winget install Gyan.FFmpeg` — or `choco install ffmpeg` |
| **macOS** | `brew install ffmpeg` |
| **Ubuntu/Debian** | `sudo apt update && sudo apt install ffmpeg` |
| **Fedora** | `sudo dnf install ffmpeg` |
| **Arch** | `sudo pacman -S ffmpeg` |

Verify with `ffmpeg -version` **in a new terminal** (Windows needs a fresh
shell after install so `PATH` refreshes).

### Ollama (optional — recommended)

Without Ollama everything still works: Clip-tool falls back to a heuristic
scorer that finds solid moments, just with less nuanced titles.

| OS | Command |
|---|---|
| **Windows** | Download from [ollama.com/download](https://ollama.com/download) |
| **macOS** | `brew install ollama` then `ollama serve` |
| **Linux** | `curl -fsSL https://ollama.com/install.sh \| sh` |

Then pull a model:

```bash
ollama pull llama3.2       # 2 GB — fast, good default
ollama pull llama3.2:1b    # 1.3 GB — for low-RAM machines
ollama pull mistral        # 4 GB — higher quality, slower
```

Point Clip-tool at a different model with `CLIPTOOL_OLLAMA_MODEL=mistral`.

---

## Using the app

1. **Paste URLs** — one per line, up to 10.
2. **Set clips per video** — slider, 1 to 10.
3. **Pick a mode**
   - 🔥 **Viral moments** — funny, shocking, emotional, surprising
   - 📚 **Key insights** — educational takeaways that stand alone
   - 🎯 **Custom prompt** — e.g. *"moments where the guest disagrees, or gives concrete numbers"*
4. **Advanced options** (optional) — subtitle burn-in, aspect ratio, re-encode, Whisper model.
5. **Generate clips** — watch progress move through
   *downloading → transcribing → analyzing → clipping*.
6. **Preview, download, or ZIP** the results. The collapsible console log at the
   bottom shows exactly what is happening.

`Ctrl/Cmd + Enter` starts a job from anywhere on the page.

---

## Output structure

```
output/
└── My-Video-Title/
    ├── clip_01.mp4          # the clip
    ├── clip_01.jpg          # poster thumbnail
    ├── clip_02.mp4
    ├── clip_02.jpg
    ├── metadata.json        # full details, machine-readable
    ├── metadata.csv         # same, spreadsheet-friendly
    ├── transcript.json      # full transcript with timestamps
    └── transcript.srt       # full transcript as subtitles
```

`metadata.json` per clip:

```json
{
  "clip_index": 1,
  "filename": "clip_01.mp4",
  "start": 132.4, "end": 171.8,
  "start_hms": "00:02:12", "end_hms": "00:02:51",
  "duration": 39.4,
  "title": "The 73% Money Mistake",
  "caption": "Most people never check this. #money #finance",
  "reason": "Strong hook plus a surprising statistic.",
  "score": 6.42,
  "source": "llm",
  "orientation": "vertical",
  "subtitles_burned": true,
  "transcript_snippet": "This is the single biggest mistake..."
}
```

---

## Project structure

```
Clip-tool/
├── run.py                        # launcher: dependency check → server → browser
├── requirements.txt
├── README.md
├── app/
│   ├── __init__.py
│   ├── config.py                 # all settings, env-var overridable
│   ├── main.py                   # FastAPI routes + REST API
│   ├── utils.py                  # slugify, timestamps, subprocess helpers
│   ├── services/
│   │   ├── __init__.py
│   │   ├── dependencies.py       # first-run checks + friendly install hints
│   │   ├── downloader.py         # yt-dlp integration
│   │   ├── transcriber.py        # faster-whisper + SRT generation
│   │   ├── analyzer.py           # LLM prompting + heuristic fallback scorer
│   │   ├── clipper.py            # FFmpeg cutting, cropping, burn-in
│   │   ├── jobs.py               # job state, progress, logs, cancellation
│   │   └── pipeline.py           # orchestration + metadata export
│   └── static/
│       ├── index.html            # UI markup
│       ├── styles.css            # dark/light theming
│       └── app.js                # frontend logic (vanilla, no build step)
├── tests/
│   ├── test_pipeline_units.py
│   └── test_api.py
├── output/                       # generated clips (git-ignored)
├── downloads/                    # cached source videos (git-ignored)
└── .cache/                       # Whisper weights + transcripts (git-ignored)
```

---

## Technology choices

**Python over Node.js.** The entire ML ecosystem this depends on — Whisper,
CTranslate2, yt-dlp — is Python-native. Node would mean shelling out to Python
anyway, adding a process boundary for no benefit.

**FastAPI over Gradio/Streamlit.** This app needs long-running background jobs,
per-stage progress, in-browser video playback with HTTP range requests, and ZIP
downloads. Gradio and Streamlit re-run scripts on interaction and fight you on
all four. FastAPI handles them natively and still serves a single-page frontend
with zero build tooling.

**faster-whisper over openai-whisper.** ~4x faster on CPU, roughly half the
RAM, and it skips the ~2 GB PyTorch download entirely.

**Vanilla JS, no CDN.** No npm, no build step, and the UI works fully offline —
which matters for a tool whose whole point is running locally.

---

## Configuration

Every setting is an environment variable — no code edits needed.

| Variable | Default | Description |
|---|---|---|
| `CLIPTOOL_PORT` | `8000` | Server port |
| `CLIPTOOL_HOST` | `127.0.0.1` | Bind address |
| `CLIPTOOL_WHISPER_MODEL` | `small` | `tiny`/`base`/`small`/`medium`/`large-v3` |
| `CLIPTOOL_WHISPER_DEVICE` | `auto` | `auto`/`cpu`/`cuda` |
| `CLIPTOOL_OLLAMA_MODEL` | `llama3.2` | Any model you have pulled |
| `OLLAMA_HOST` | `http://127.0.0.1:11434` | Ollama endpoint |
| `CLIPTOOL_MIN_CLIP_SECONDS` | `15` | Shortest allowed clip |
| `CLIPTOOL_MAX_CLIP_SECONDS` | `75` | Longest allowed clip |
| `CLIPTOOL_TARGET_CLIP_SECONDS` | `40` | Preferred clip length |
| `CLIPTOOL_MAX_HEIGHT` | `1080` | Max download resolution |
| `CLIPTOOL_KEEP_SOURCE_VIDEO` | `1` | Set `0` to delete sources after clipping |
| `CLIPTOOL_OUTPUT_DIR` | `./output` | Where clips are written |

Example:

```bash
CLIPTOOL_WHISPER_MODEL=medium CLIPTOOL_OLLAMA_MODEL=mistral python run.py
```

### Launcher flags

```bash
python run.py --check         # verify dependencies and exit
python run.py --port 8080     # custom port
python run.py --no-browser    # don't auto-open a browser
python run.py --reload        # auto-reload on code changes (development)
```

---

## Performance

Rough timings for a 20-minute video on a modern 8-core laptop CPU:

| Stage | Time |
|---|---|
| Download (1080p) | 20–60 s |
| Transcribe (`small`) | 2–4 min |
| Analyze (llama3.2) | 20–60 s |
| Clip (stream copy) | 2–5 s per clip |
| Clip (re-encode + subs) | 15–40 s per clip |

Speed tips: use `tiny`/`base` Whisper models, keep **Keep source framing**
selected to enable stream copy, and use `llama3.2:1b` on low-RAM machines. A
CUDA GPU makes transcription 5–10x faster (`CLIPTOOL_WHISPER_DEVICE=cuda`).

Transcripts are cached in `.cache/`, so re-running the same video is instant
through the transcription stage.

---

## Troubleshooting

**"FFmpeg not found"** — Install it (table above) and open a *new* terminal.
Check with `ffmpeg -version`. If it lives somewhere unusual, set
`CLIPTOOL_FFMPEG=/full/path/to/ffmpeg` and `CLIPTOOL_FFPROBE=...`.

**"Sign in to confirm you're not a bot"** — YouTube occasionally challenges
datacenter/VPN IPs. Update first: `pip install -U yt-dlp`. If it persists, pass
browser cookies by editing the `opts` dict in `app/services/downloader.py`:

```python
"cookiesfrombrowser": ("chrome",),   # or "firefox", "edge"
```

**"Ollama not reachable"** — Harmless: the heuristic scorer takes over. To fix,
run `ollama serve`, confirm with `curl http://127.0.0.1:11434/api/tags`, and
make sure the model is pulled.

**Transcription is very slow** — Use a smaller model
(`CLIPTOOL_WHISPER_MODEL=base`). `small` is ~2-4 min per 20 min of audio on CPU;
`tiny` is roughly 4x faster with somewhat lower accuracy.

**"No speech detected"** — The video has no spoken audio (music-only videos
can't be analysed by transcript).

**Clips start/end mid-sentence** — Enable **Re-encode for accuracy**. Stream
copy can only cut on keyframes, which may shift boundaries by a second or two.

**Disk filling up** — Source videos are kept in `downloads/` for re-runs. Set
`CLIPTOOL_KEEP_SOURCE_VIDEO=0`, or call
`POST /api/maintenance/clear-downloads`.

---

## API reference

Clip-tool is a normal REST service; the UI is just one client.

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/api/health` | Liveness check |
| `GET` | `/api/dependencies?refresh=true` | Dependency report |
| `GET` | `/api/config` | Limits, modes, models |
| `POST` | `/api/jobs` | Start a job |
| `GET` | `/api/jobs/{id}?log_since=N` | Status, progress, incremental logs |
| `POST` | `/api/jobs/{id}/cancel` | Cancel a running job |
| `GET` | `/api/files/{folder}/{file}` | Stream a clip (range requests supported) |
| `GET` | `/api/download/folder/{folder}` | ZIP one video's clips |
| `GET` | `/api/download/job/{id}` | ZIP an entire job |
| `GET` | `/api/library` | All previously generated clips |
| `DELETE` | `/api/library/{folder}` | Delete a results folder |

```bash
curl -X POST http://127.0.0.1:8000/api/jobs \
  -H 'Content-Type: application/json' \
  -d '{"urls":["https://youtu.be/VIDEO_ID"],"clips_per_video":3,"mode":"viral"}'
```

Interactive docs are at `/docs` while the server is running.

---

## Tests

```bash
pip install pytest httpx
pytest tests/ -q
```

56 tests covering timestamp parsing, slugification, transcript handling, SRT
generation, heuristic clip selection, LLM JSON parsing (including malformed
model output), job state and progress, URL validation, short-video and unicode
edge cases, and API contracts including path-traversal protection. They need no
network, FFmpeg, or Ollama.

---

## Privacy & licence

Everything runs locally. The only network traffic is downloading the YouTube
videos you request, plus a one-time Whisper model fetch. No telemetry, no
accounts, no API keys.

MIT licensed. Respect YouTube's Terms of Service and copyright law — download
and clip only content you have the right to use.
