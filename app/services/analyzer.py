"""Find clip-worthy moments in a transcript.

Two strategies, in order of preference:

1. Local LLM via Ollama — reads the timestamped transcript and returns JSON
   segments with a title, caption and reason.
2. Heuristic scorer — a pure-Python fallback (no dependencies, no model) that
   scores sentence windows on hook words, questions, numbers, emotion and
   speech density. Used automatically when Ollama is unavailable.

Both paths return the same `ClipCandidate` shape, so the rest of the pipeline
does not care which one ran.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from typing import Callable

from .. import config
from ..utils import format_timestamp, parse_timestamp
from .transcriber import Transcript

LogFn = Callable[[str], None]

MODES = {
    "viral": {
        "label": "Viral moments",
        "emoji": "\U0001f525",
        "description": "Funny, shocking, emotional or surprising moments that stop the scroll.",
        "instruction": (
            "Find the most VIRAL, share-worthy moments: strong opinions, surprising claims, "
            "funny exchanges, emotional beats, bold predictions, or dramatic reveals. "
            "Prefer moments with a punchy hook in the first three seconds."
        ),
    },
    "insights": {
        "label": "Key insights",
        "emoji": "\U0001f4da",
        "description": "Educational, informative takeaways that stand alone.",
        "instruction": (
            "Find the most valuable EDUCATIONAL takeaways: clear explanations, frameworks, "
            "step-by-step advice, data points, and self-contained lessons. Each clip must make "
            "sense without the rest of the video."
        ),
    },
    "custom": {
        "label": "Custom prompt",
        "emoji": "\U0001f3af",
        "description": "You describe exactly what kind of clips you want.",
        "instruction": "",
    },
}

# Words that tend to mark a hook, a payoff, or an emotional spike.
_HOOK_WORDS = {
    "amazing", "incredible", "unbelievable", "shocking", "crazy", "insane", "wild",
    "secret", "nobody", "never", "always", "biggest", "worst", "best", "huge",
    "mistake", "truth", "actually", "surprising", "hilarious", "love", "hate",
    "important", "critical", "remember", "key", "reason", "why", "how", "trick",
    "lesson", "warning", "danger", "proof", "result", "changed", "realized",
    "discovered", "breakthrough", "finally", "honestly", "literally",
}
_INSIGHT_WORDS = {
    "because", "therefore", "means", "principle", "framework", "strategy", "process",
    "step", "first", "second", "third", "example", "research", "study", "data",
    "learn", "understand", "explain", "definition", "rule", "method", "system",
    "approach", "result", "evidence", "conclusion", "takeaway",
}
_FILLER_WORDS = {"um", "uh", "like", "you know", "i mean", "sort of", "kind of", "right?"}
_SENTENCE_END = re.compile(r"[.!?]\s*$")


@dataclass
class ClipCandidate:
    start: float
    end: float
    title: str = ""
    caption: str = ""
    reason: str = ""
    score: float = 0.0
    source: str = "heuristic"
    transcript_snippet: str = field(default="", repr=False)

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)

    def to_dict(self) -> dict:
        return {
            "start": round(self.start, 2),
            "end": round(self.end, 2),
            "start_hms": format_timestamp(self.start),
            "end_hms": format_timestamp(self.end),
            "duration": round(self.duration, 2),
            "title": self.title,
            "caption": self.caption,
            "reason": self.reason,
            "score": round(self.score, 3),
            "source": self.source,
            "transcript_snippet": self.transcript_snippet,
        }


class AnalysisError(RuntimeError):
    pass


# --------------------------------------------------------------------------
# Public entry point
# --------------------------------------------------------------------------

def find_clips(
    transcript: Transcript,
    *,
    num_clips: int,
    mode: str = "viral",
    custom_prompt: str = "",
    video_title: str = "",
    use_llm: bool = True,
    on_log: LogFn | None = None,
) -> list[ClipCandidate]:
    """Return up to `num_clips` non-overlapping, duration-bounded candidates."""
    log = on_log or (lambda _m: None)
    num_clips = max(1, min(int(num_clips), config.MAX_CLIPS_PER_VIDEO))

    if not transcript.segments:
        raise AnalysisError("Transcript is empty; nothing to analyse.")

    candidates: list[ClipCandidate] = []
    if use_llm:
        try:
            candidates = _llm_candidates(
                transcript,
                num_clips=num_clips,
                mode=mode,
                custom_prompt=custom_prompt,
                video_title=video_title,
                log=log,
            )
        except Exception as exc:
            if not config.ALLOW_HEURISTIC_FALLBACK:
                raise AnalysisError(str(exc)) from exc
            log(f"LLM analysis unavailable ({exc}). Falling back to heuristic scoring.")
            candidates = []

    if not candidates:
        log("Scoring transcript with the built-in heuristic engine.")
        candidates = _heuristic_candidates(transcript, num_clips=num_clips, mode=mode, custom_prompt=custom_prompt)

    cleaned = _postprocess(candidates, transcript, num_clips)
    if not cleaned:
        # Last resort: evenly spaced windows so the user still gets output.
        log("No strong candidates found; using evenly spaced fallback windows.")
        cleaned = _postprocess(_even_windows(transcript, num_clips), transcript, num_clips)

    for clip in cleaned:
        if not clip.transcript_snippet:
            clip.transcript_snippet = transcript.text_between(clip.start, clip.end)
        if not clip.title:
            clip.title = _title_from_text(clip.transcript_snippet)
        if not clip.caption:
            clip.caption = _caption_from_text(clip.transcript_snippet, clip.title)
    return cleaned


# --------------------------------------------------------------------------
# LLM path
# --------------------------------------------------------------------------

_SYSTEM_PROMPT = (
    "You are a professional short-form video editor who finds the strongest standalone "
    "moments in long videos. You always answer with strict, valid JSON and nothing else."
)


def _build_prompt(
    transcript_text: str,
    *,
    num_clips: int,
    mode: str,
    custom_prompt: str,
    video_title: str,
) -> str:
    mode_conf = MODES.get(mode, MODES["viral"])
    if mode == "custom" and custom_prompt.strip():
        instruction = (
            "The user wants clips matching this description:\n"
            f"\"\"\"{custom_prompt.strip()[:800]}\"\"\"\n"
            "Select moments that match that description as closely as possible."
        )
    else:
        instruction = mode_conf["instruction"] or MODES["viral"]["instruction"]

    return f"""Video title: {video_title or "(unknown)"}

TASK
{instruction}

Pick exactly {num_clips} moment(s) from the transcript below.

RULES
- Each clip must be between {config.MIN_CLIP_SECONDS} and {config.MAX_CLIP_SECONDS} seconds long
  (aim for about {config.TARGET_CLIP_SECONDS} seconds).
- Clips must NOT overlap each other.
- Start on a complete thought; do not start or end mid-sentence.
- "start" and "end" must be timestamps copied from the transcript in HH:MM:SS form.
- "title" is a punchy social caption, max 60 characters, no hashtags, no quotes.
- "caption" is one sentence for the post body, max 140 characters; you may add up to 3 hashtags.
- "reason" is a short note on why this moment works as a short.

OUTPUT FORMAT
Return ONLY a JSON object of this exact shape, with no markdown fences and no commentary:
{{"clips": [{{"start": "00:01:23", "end": "00:02:01", "title": "...", "caption": "...", "reason": "..."}}]}}

TRANSCRIPT
{transcript_text}
"""


def _llm_candidates(
    transcript: Transcript,
    *,
    num_clips: int,
    mode: str,
    custom_prompt: str,
    video_title: str,
    log: LogFn,
) -> list[ClipCandidate]:
    chunks = _chunk_transcript(transcript)
    log(f"Asking local LLM ({config.OLLAMA_MODEL}) for {num_clips} clip(s) across {len(chunks)} transcript chunk(s).")

    per_chunk = num_clips if len(chunks) == 1 else max(2, math.ceil(num_clips / len(chunks)) + 1)
    collected: list[ClipCandidate] = []

    for i, chunk_text in enumerate(chunks, start=1):
        if len(chunks) > 1:
            log(f"  LLM pass {i}/{len(chunks)}")
        prompt = _build_prompt(
            chunk_text,
            num_clips=per_chunk,
            mode=mode,
            custom_prompt=custom_prompt,
            video_title=video_title,
        )
        raw = _ollama_generate(prompt)
        parsed = _parse_llm_json(raw)
        for item in parsed:
            candidate = _candidate_from_llm(item, transcript)
            if candidate:
                collected.append(candidate)

    if not collected:
        raise AnalysisError("The local LLM did not return any usable clip timestamps.")

    log(f"LLM proposed {len(collected)} candidate moment(s).")
    return collected


def _ollama_generate(prompt: str) -> str:
    import urllib.error
    import urllib.request

    payload = json.dumps(
        {
            "model": config.OLLAMA_MODEL,
            "prompt": prompt,
            "system": _SYSTEM_PROMPT,
            "stream": False,
            "format": "json",
            "options": {"temperature": 0.4, "num_predict": 1600},
        }
    ).encode("utf-8")
    request = urllib.request.Request(
        f"{config.OLLAMA_HOST}/api/generate",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=config.OLLAMA_TIMEOUT) as resp:
            body = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")[:200] if hasattr(exc, "read") else str(exc)
        if exc.code == 404:
            raise AnalysisError(
                f"Ollama model '{config.OLLAMA_MODEL}' is not installed. "
                f"Run: ollama pull {config.OLLAMA_MODEL}"
            ) from exc
        raise AnalysisError(f"Ollama returned HTTP {exc.code}: {detail}") from exc
    except urllib.error.URLError as exc:
        raise AnalysisError(
            f"Cannot reach Ollama at {config.OLLAMA_HOST} ({getattr(exc, 'reason', exc)})."
        ) from exc
    except TimeoutError as exc:
        raise AnalysisError(
            f"Ollama timed out after {config.OLLAMA_TIMEOUT}s. Try a smaller model such as llama3.2:1b."
        ) from exc
    return body.get("response", "") or ""


def _parse_llm_json(raw: str) -> list[dict]:
    """Tolerant JSON extraction — models like to wrap output in prose/fences."""
    text = (raw or "").strip()
    if not text:
        return []
    text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.MULTILINE).strip()

    data = None
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        for match in re.finditer(r"\{.*\}|\[.*\]", text, re.DOTALL):
            try:
                data = json.loads(match.group(0))
                break
            except json.JSONDecodeError:
                continue
    if data is None:
        return []

    if isinstance(data, dict):
        for key in ("clips", "segments", "moments", "results", "items", "data"):
            if isinstance(data.get(key), list):
                return [i for i in data[key] if isinstance(i, dict)]
        if "start" in data and "end" in data:
            return [data]
        return []
    if isinstance(data, list):
        return [i for i in data if isinstance(i, dict)]
    return []


def _candidate_from_llm(item: dict, transcript: Transcript) -> ClipCandidate | None:
    start_raw = item.get("start", item.get("start_time", item.get("from")))
    end_raw = item.get("end", item.get("end_time", item.get("to")))
    try:
        start = parse_timestamp(start_raw)
        end = parse_timestamp(end_raw)
    except (ValueError, TypeError):
        return None
    if end <= start:
        return None
    limit = transcript.duration or (transcript.segments[-1].end if transcript.segments else 0)
    if limit and start >= limit:
        return None

    def _clean(value, fallback: str = "") -> str:
        text = str(value or fallback).strip().strip('"').strip()
        return re.sub(r"\s+", " ", text)

    return ClipCandidate(
        start=start,
        end=min(end, limit) if limit else end,
        title=_clean(item.get("title") or item.get("caption"))[:90],
        caption=_clean(item.get("caption") or item.get("description"))[:200],
        reason=_clean(item.get("reason") or item.get("why"))[:300],
        score=float(item.get("score") or 1.0),
        source="llm",
    )


def _chunk_transcript(transcript: Transcript, max_chars: int = 9000) -> list[str]:
    """Split a long transcript into LLM-sized chunks on segment boundaries."""
    chunks: list[str] = []
    current: list[str] = []
    size = 0
    for seg in transcript.segments:
        line = f"[{format_timestamp(seg.start)}] {seg.text}"
        if size + len(line) > max_chars and current:
            chunks.append("\n".join(current))
            current, size = [], 0
        current.append(line)
        size += len(line) + 1
    if current:
        chunks.append("\n".join(current))
    return chunks or [""]


# --------------------------------------------------------------------------
# Heuristic path
# --------------------------------------------------------------------------

def _heuristic_candidates(
    transcript: Transcript, *, num_clips: int, mode: str, custom_prompt: str
) -> list[ClipCandidate]:
    """Slide a window over segments and score each window."""
    segments = transcript.segments
    if not segments:
        return []

    keywords = _INSIGHT_WORDS if mode == "insights" else _HOOK_WORDS
    custom_terms = {
        w.lower()
        for w in re.findall(r"[a-zA-Z']{4,}", custom_prompt or "")
        if w.lower() not in {"clip", "clips", "video", "moment", "moments", "about", "with", "that", "this"}
    }

    windows: list[ClipCandidate] = []
    for i in range(len(segments)):
        start_seg = segments[i]
        for j in range(i, len(segments)):
            end_seg = segments[j]
            duration = end_seg.end - start_seg.start
            if duration < config.MIN_CLIP_SECONDS:
                continue
            if duration > config.MAX_CLIP_SECONDS:
                break
            text = " ".join(s.text for s in segments[i : j + 1])
            score = _score_window(text, duration, keywords, custom_terms, ends_clean=bool(_SENTENCE_END.search(end_seg.text)))
            windows.append(
                ClipCandidate(
                    start=start_seg.start,
                    end=end_seg.end,
                    score=score,
                    source="heuristic",
                    reason="Selected by keyword, question and speech-density scoring.",
                    transcript_snippet=text,
                )
            )
    windows.sort(key=lambda c: c.score, reverse=True)
    return windows[: max(num_clips * 25, 200)]


def _score_window(
    text: str, duration: float, keywords: set[str], custom_terms: set[str], *, ends_clean: bool
) -> float:
    lowered = text.lower()
    words = re.findall(r"[a-zA-Z']+", lowered)
    if not words:
        return 0.0

    word_count = len(words)
    unique_ratio = len(set(words)) / word_count

    keyword_hits = sum(1 for w in words if w in keywords)
    keyword_score = min(keyword_hits / 6.0, 1.0) * 2.2

    custom_hits = sum(1 for w in words if w in custom_terms) if custom_terms else 0
    custom_score = min(custom_hits / 4.0, 1.0) * 3.0

    question_score = min(lowered.count("?") * 0.6, 1.2)
    number_score = min(len(re.findall(r"\b\d[\d,.]*\b", lowered)) * 0.25, 1.0)
    emphasis_score = min(len(re.findall(r"[!]", text)) * 0.3, 0.9)

    # Words per second: too low means dead air, too high means a rushed ramble.
    wps = word_count / max(duration, 1.0)
    density_score = 1.2 * math.exp(-((wps - 2.6) ** 2) / 1.6)

    filler_hits = sum(lowered.count(f) for f in _FILLER_WORDS)
    filler_penalty = min(filler_hits / max(word_count / 25.0, 1.0), 2.0) * 0.5

    # Prefer durations near the target length.
    length_score = 1.4 * math.exp(-((duration - config.TARGET_CLIP_SECONDS) ** 2) / (2 * 18.0**2))
    boundary_bonus = 0.6 if ends_clean else 0.0
    variety_score = unique_ratio * 0.8

    return max(
        0.0,
        keyword_score + custom_score + question_score + number_score + emphasis_score
        + density_score + length_score + boundary_bonus + variety_score - filler_penalty,
    )


def _even_windows(transcript: Transcript, num_clips: int) -> list[ClipCandidate]:
    total = transcript.duration or (transcript.segments[-1].end if transcript.segments else 0)
    if total <= 0:
        return []
    length = min(config.TARGET_CLIP_SECONDS, max(config.MIN_CLIP_SECONDS, total / max(num_clips, 1)))
    stride = total / max(num_clips, 1)
    out: list[ClipCandidate] = []
    for i in range(num_clips):
        start = min(i * stride, max(0.0, total - length))
        out.append(
            ClipCandidate(
                start=start,
                end=min(start + length, total),
                score=0.1,
                source="fallback",
                reason="Evenly spaced fallback window.",
            )
        )
    return out


# --------------------------------------------------------------------------
# Post-processing shared by both paths
# --------------------------------------------------------------------------

def _postprocess(candidates: list[ClipCandidate], transcript: Transcript, num_clips: int) -> list[ClipCandidate]:
    """Snap to sentence boundaries, clamp duration, drop overlaps, rank."""
    total = transcript.duration or (transcript.segments[-1].end if transcript.segments else 0)
    prepared: list[ClipCandidate] = []

    # A video can be shorter than the configured minimum (YouTube Shorts).
    # In that case the whole video is the clip, so the floor must adapt rather
    # than discard every candidate.
    hard_floor = max(5.0, config.MIN_CLIP_SECONDS * 0.5)
    if total:
        hard_floor = min(hard_floor, total)

    for cand in candidates:
        start, end = _snap_to_segments(cand.start, cand.end, transcript)
        if total:
            start = max(0.0, min(start, max(0.0, total - 1.0)))
            end = min(end, total)
        duration = end - start

        if duration < config.MIN_CLIP_SECONDS:
            end = min(start + config.TARGET_CLIP_SECONDS, total or start + config.TARGET_CLIP_SECONDS)
            start = max(0.0, min(start, end - config.MIN_CLIP_SECONDS))
            duration = end - start
        if duration > config.MAX_CLIP_SECONDS:
            end = start + config.MAX_CLIP_SECONDS
            duration = end - start
        if duration < hard_floor:
            continue

        cand.start, cand.end = start, end
        cand.transcript_snippet = cand.transcript_snippet or transcript.text_between(start, end)
        if not cand.transcript_snippet.strip():
            continue
        prepared.append(cand)

    prepared.sort(key=lambda c: (-c.score, c.start))

    selected: list[ClipCandidate] = []
    for cand in prepared:
        if any(_overlap_ratio(cand, chosen) > 0.15 for chosen in selected):
            continue
        selected.append(cand)
        if len(selected) >= num_clips:
            break

    selected.sort(key=lambda c: c.start)
    return selected


def _snap_to_segments(start: float, end: float, transcript: Transcript) -> tuple[float, float]:
    """Move boundaries to the nearest transcript segment edges."""
    segments = transcript.segments
    if not segments:
        return start, end
    starts = [s.start for s in segments]
    ends = [s.end for s in segments]
    snapped_start = min(starts, key=lambda v: abs(v - start))
    if abs(snapped_start - start) > 3.0:
        snapped_start = start
    snapped_end = min(ends, key=lambda v: abs(v - end))
    if abs(snapped_end - end) > 3.0:
        snapped_end = end
    if snapped_end <= snapped_start:
        snapped_end = snapped_start + max(config.MIN_CLIP_SECONDS, end - start)
    return snapped_start, snapped_end


def _overlap_ratio(a: ClipCandidate, b: ClipCandidate) -> float:
    overlap = max(0.0, min(a.end, b.end) - max(a.start, b.start))
    shortest = min(a.duration, b.duration) or 1.0
    return overlap / shortest


def _title_from_text(text: str, max_len: int = 60) -> str:
    """Readable title from the opening sentence, used when the LLM is absent."""
    cleaned = re.sub(r"\s+", " ", (text or "").strip())
    if not cleaned:
        return "Untitled clip"
    sentence = re.split(r"(?<=[.!?])\s+", cleaned)[0]
    for filler in ("um ", "uh ", "so ", "and ", "but ", "like "):
        if sentence.lower().startswith(filler):
            sentence = sentence[len(filler):]
    sentence = sentence.strip(" ,.-").strip()
    if len(sentence) > max_len:
        sentence = sentence[:max_len].rsplit(" ", 1)[0] + "..."
    return (sentence[:1].upper() + sentence[1:]) or "Untitled clip"


def _caption_from_text(text: str, title: str, max_len: int = 140) -> str:
    cleaned = re.sub(r"\s+", " ", (text or "").strip())
    if not cleaned:
        return title
    if len(cleaned) > max_len:
        cleaned = cleaned[:max_len].rsplit(" ", 1)[0] + "..."
    return cleaned


def generate_titles(
    clips: list[ClipCandidate],
    *,
    mode: str = "viral",
    video_title: str = "",
    on_log: LogFn | None = None,
) -> None:
    """Ask the local LLM for a title/caption for clips that lack a good one.

    Used when the heuristic scorer picked the moments: it finds timestamps well
    but writes dull titles. Failures are non-fatal — the derived title stays.
    """
    log = on_log or (lambda _m: None)
    pending = [c for c in clips if c.source != "llm" and c.transcript_snippet.strip()]
    if not pending:
        return
    tone = (
        "punchy and curiosity-driven, like a top-performing TikTok caption"
        if mode != "insights"
        else "clear and informative, promising a concrete takeaway"
    )
    for clip in pending:
        prompt = (
            f"Video: {video_title or '(unknown)'}\n\n"
            f"Below is the transcript of a {clip.duration:.0f}-second short-form clip.\n"
            f"Write a title and caption that are {tone}.\n\n"
            "Rules: title max 60 characters, no quotes, no hashtags. "
            "Caption max 140 characters, may include up to 3 hashtags.\n"
            'Return ONLY JSON: {"title": "...", "caption": "..."}\n\n'
            f"TRANSCRIPT\n{clip.transcript_snippet[:2000]}"
        )
        try:
            parsed = _parse_llm_json(_ollama_generate(prompt))
        except Exception as exc:
            log(f"Title generation skipped ({exc}).")
            return
        if not parsed:
            continue
        item = parsed[0]
        title = re.sub(r"\s+", " ", str(item.get("title") or "").strip().strip('"'))
        caption = re.sub(r"\s+", " ", str(item.get("caption") or "").strip().strip('"'))
        if title:
            clip.title = title[:90]
        if caption:
            clip.caption = caption[:200]
    log("Generated titles/captions with the local LLM.")


def available_modes() -> list[dict]:
    return [
        {"id": key, "label": val["label"], "emoji": val["emoji"], "description": val["description"]}
        for key, val in MODES.items()
    ]
