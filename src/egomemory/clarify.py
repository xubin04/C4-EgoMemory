"""Visual review, ambiguity clarification, and guarded counting pilot logic."""

from __future__ import annotations

import base64
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import re
import time
from typing import Any, Sequence

import cv2
from openai import OpenAI

from .datasets import PublicGroundVQAQuestion
from .video import VideoTimeline, format_clock
from .vlm import _make_client, _retry_delay, _retryable, parse_json_object

_COUNT_PATTERN = re.compile(
    r"\b(how many|how often|number of|count)\b|\btimes\b(?:\s+did\s+i|\s+have\s+i)?",
    re.IGNORECASE,
)

# Conservative language filter for a proposed follow-up, separate from the VLM.
_SCOPE = re.compile(
    r"\b(?:overall|main|dominant|primary|first|last|earlier|later|previous|before|after)\b"
    r"|\b\d{1,2}:\d{2}\b|\b(?:that|which|where|when)\s+(?:I|we|you)\s+\w+"
    r"|\b\w+\s+(?:I|we|you)\s+(?:used|picked|moved|handled|held|opened|closed|placed)\b"
    r"|\b(?:red|yellow|blue|green|orange|black|white|purple|brown|gray|beige|striped|spotted)\b",
    re.I,
)


def needs_count(question: str) -> bool:
    return bool(_COUNT_PATTERN.search(question or ""))


def select_interval(
    timeline: VideoTimeline,
    query_time: float,
    bounds: tuple[float, float],
    count: int = 24,
) -> list[float]:
    lo = max(timeline.start, min(query_time, float(bounds[0])))
    hi = min(timeline.end, min(query_time, float(bounds[1])))
    if hi < lo:
        lo, hi = hi, lo
    return timeline.sample_uniform(lo, hi, count)


def parse_followup(raw: str | dict[str, Any]) -> tuple[str | None, dict[str, Any]]:
    payload = parse_json_object(raw) if isinstance(raw, str) else dict(raw)
    if "ask" in payload:
        ask_flag = bool(payload.get("ask"))
        followup = str(payload.get("followup") or payload.get("clarification_question") or "").strip()
    else:
        ask_flag = bool(payload.get("ambiguous") or payload.get("followup"))
        followup = str(payload.get("clarification_question") or payload.get("followup") or "").strip()
    if not ask_flag or not followup:
        return None, payload
    return followup, payload


def unique_events(frames: Sequence[int]) -> list[int]:
    seen: set[int] = set()
    ordered: list[int] = []
    for idx in frames:
        val = int(idx)
        if val not in seen:
            seen.add(val)
            ordered.append(val)
    return ordered


def match_count(estimate: int | None, choices: Sequence[str]) -> str | None:
    if estimate is None:
        return None
    target = str(int(estimate))
    for letter, text in zip("ABCD", choices):
        numbers = re.findall(r"\d+", str(text))
        if numbers and numbers[0] == target:
            return letter
        if str(text).strip().lower() == target:
            return letter
    return None


def guarded_followup(question: str, proposed: str | None) -> str | None:
    """Only inspect public question text and return neutral follow-up if underspecified."""
    if not proposed or not str(proposed).strip() or _SCOPE.search(question):
        return None
    if needs_count(question):
        return "Which activity or time period should I count, and what should count as one?"
    if re.search(r"\bcolou?r\b", question, re.I):
        return "Which one or which part do you mean? You can describe the time or the action."
    return "Which one do you mean? You can describe its appearance or when you handled it."


def clarified_input(question: PublicGroundVQAQuestion, reply: str) -> PublicGroundVQAQuestion:
    clarification = reply.strip()
    if not clarification:
        return question
    updated = f"{question.question} (Clarification: {clarification})"
    return replace(question, question=updated)


def same_intent(original: str, rewritten: str) -> bool:
    """Reject intent drift (e.g., location query rewritten to counting or identity)."""
    def kind(text: str) -> str:
        if needs_count(text):
            return "count"
        if re.match(r"^\s*where\b", text, re.I):
            return "where"
        if re.match(r"^\s*what\s+(?:\w+\s+)?colou?r\b", text, re.I):
            return "color"
        parts = text.lower().strip().split()
        return parts[0] if parts else ""

    return kind(original) == kind(rewritten)


def rewrite_clarified_question(
    question: PublicGroundVQAQuestion,
    followup: str,
    reply: str,
    cache_dir: Path,
    provider: str = "siliconflow",
    model: str = "Qwen/Qwen3-VL-8B-Instruct",
    base_url: str | None = None,
    client: OpenAI | None = None,
) -> dict[str, Any]:
    """Rewrite an underspecified question into a standalone question using cached text completion."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    key_raw = json.dumps(
        {
            "v": "clarify-rewrite-v1",
            "model": model,
            "qid": question.question_id,
            "question": question.question,
            "followup": followup,
            "reply": reply,
        },
        sort_keys=True,
    )
    cache_path = cache_dir / f"{hashlib.sha256(key_raw.encode('utf-8')).hexdigest()[:20]}.json"
    if cache_path.exists():
        data = json.loads(cache_path.read_text(encoding="utf-8"))
        data["cache_hit"] = True
        return data

    api_client = client or _make_client(provider, base_url)
    sys_prompt = (
        "Rewrite the original question as a single standalone English question incorporating the user reply "
        "to identify the intended object, time, action or scope. Keep the user's first-person perspective. "
        "Do not answer it. Preserve all distinguishing details and add none. Output only the rewritten question."
    )
    user_prompt = f"Question: {question.question}\nFollow-up: {followup}\nUser reply: {reply}"
    started = time.perf_counter()
    resp = None
    for attempt in range(4):
        try:
            resp = api_client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                max_tokens=120,
                temperature=0.0,
            )
            break
        except Exception as exc:
            if not _retryable(exc) or attempt == 3:
                raise
            time.sleep(_retry_delay(attempt))
    latency_ms = round((time.perf_counter() - started) * 1000)
    rewritten_text = str(resp.choices[0].message.content or "").strip().strip('"')
    intent_ok = bool(rewritten_text) and same_intent(question.question, rewritten_text)
    usage = getattr(resp, "usage", None)
    data = {
        "ask": followup,
        "question": rewritten_text,
        "intent_ok": intent_ok,
        "input_tokens": int(getattr(usage, "prompt_tokens", 0) or 0),
        "output_tokens": int(getattr(usage, "completion_tokens", 0) or 0),
        "latency_ms": latency_ms,
        "cache_hit": False,
    }
    cache_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return data




def _parse_candidates(payload: dict[str, Any], query_time: float) -> list[dict[str, Any]]:
    raw_cands = payload.get("candidates")
    if not isinstance(raw_cands, list):
        return []
    out: list[dict[str, Any]] = []
    for idx, c in enumerate(raw_cands, 1):
        if not isinstance(c, dict):
            continue
        try:
            s = max(0.0, min(float(query_time), float(c.get("start_sec", 0.0))))
            e = max(s, min(float(query_time), float(c.get("end_sec", query_time))))
        except (TypeError, ValueError):
            continue
        out.append({
            "id": str(c.get("id") or f"c{idx}"),
            "desc": str(c.get("desc") or "").strip(),
            "start_sec": round(s, 3),
            "end_sec": round(e, 3),
        })
    out.sort(key=lambda item: (item["start_sec"], item["end_sec"]))
    return out


def select_candidate_span(
    candidates: Sequence[dict[str, Any]],
    reply: str,
) -> tuple[float, float] | None:
    if not candidates:
        return None
    low = (reply or "").lower()
    ordered = sorted(candidates, key=lambda c: (float(c["start_sec"]), float(c["end_sec"])))
    if re.search(r"\b(later|second|last|recent|newer|after)\b", low):
        chosen = ordered[-1]
        return float(chosen["start_sec"]), float(chosen["end_sec"])
    if re.search(r"\b(earlier|first|initial|older|before)\b", low):
        chosen = ordered[0]
        return float(chosen["start_sec"]), float(chosen["end_sec"])
    # Overlap with keywords in description
    reply_words = {w for w in re.findall(r"[a-z0-9]+", low) if len(w) >= 3}
    best = None
    best_overlap = 0
    for c in ordered:
        desc_words = {w for w in re.findall(r"[a-z0-9]+", c.get("desc", "").lower()) if len(w) >= 3}
        ov = len(reply_words & desc_words)
        if ov > best_overlap:
            best_overlap = ov
            best = c
    if best is not None:
        return float(best["start_sec"]), float(best["end_sec"])
    return None


class VisualReview:
    """Cached OpenAI-compatible VLM helper for ambiguity clarification and event counting."""

    def __init__(
        self,
        timeline: VideoTimeline,
        cache_dir: Path,
        provider: str = "siliconflow",
        model: str = "Qwen/Qwen3-VL-8B-Instruct",
        base_url: str | None = None,
        client: OpenAI | None = None,
    ) -> None:
        self.timeline = timeline
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.provider = provider
        self.model = model
        self.base_url = base_url
        self._client = client

    def _get_client(self) -> OpenAI:
        if self._client is None:
            self._client = _make_client(self.provider, self.base_url)
        return self._client

    def _encode_frames(self, times: Sequence[float], side: int = 448) -> list[dict[str, Any]]:
        content: list[dict[str, Any]] = []
        for idx, ts in enumerate(times):
            frame = self.timeline.read_frame(ts)
            h, w = frame.shape[:2]
            scale = min(1.0, side / max(h, w))
            if scale < 1.0:
                frame = cv2.resize(frame, (max(1, int(w * scale)), max(1, int(h * scale))))
            ok, encoded = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
            if not ok:
                raise RuntimeError(f"Failed to JPEG-encode frame at {ts}")
            b64 = base64.b64encode(encoded.tobytes()).decode("ascii")
            content.append({"type": "text", "text": f"Frame {idx} @ {format_clock(ts)}"})
            content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{b64}", "detail": "low"},
                }
            )
        return content

    def inspect(
        self,
        question: PublicGroundVQAQuestion,
        prompt: str,
        times: Sequence[float],
        side: int = 448,
        limit: int = 350,
    ) -> dict[str, Any]:
        safe_times = [float(t) for t in times if self.timeline.start - 1e-6 <= t <= question.query_time + 1e-6]
        key_payload = json.dumps(
            {
                "video_id": question.video_id,
                "qid": question.question_id,
                "question": question.question,
                "prompt": prompt,
                "times": safe_times,
                "side": side,
                "model": self.model,
            },
            sort_keys=True,
        )
        cache_key = hashlib.sha256(key_payload.encode("utf-8")).hexdigest()[:20]
        cache_path = self.cache_dir / f"{cache_key}.json"
        if cache_path.exists():
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            cached["cache_hit"] = True
            return cached

        content: list[dict[str, Any]] = [
            {"type": "text", "text": f"Question: {question.question}\n{prompt}"}
        ]
        content.extend(self._encode_frames(safe_times, side=side))
        client = self._get_client()
        started = time.perf_counter()
        response = None
        for attempt in range(4):
            try:
                response = client.chat.completions.create(
                    model=self.model,
                    messages=[{"role": "user", "content": content}],
                    max_tokens=limit,
                    temperature=0.0,
                )
                break
            except Exception as exc:
                if not _retryable(exc) or attempt == 3:
                    raise
                time.sleep(_retry_delay(attempt))
        latency_ms = round((time.perf_counter() - started) * 1000)
        raw = response.choices[0].message.content or "{}"
        parsed = parse_json_object(raw)
        usage = getattr(response, "usage", None)
        record = {
            "question_id": question.question_id,
            "times": safe_times,
            "raw": raw,
            "result": parsed,
            "input_tokens": int(getattr(usage, "prompt_tokens", 0) or 0),
            "output_tokens": int(getattr(usage, "completion_tokens", 0) or 0),
            "latency_ms": latency_ms,
            "cache_hit": False,
        }
        cache_path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        return record

    def clarify(self, question: PublicGroundVQAQuestion) -> tuple[str | None, dict[str, Any]]:
        times = self.timeline.sample_uniform(self.timeline.start, question.query_time, 24)
        prompt = (
            "Decide if clarification is needed BEFORE answering.\n"
            "Look for competing plausible referents, repeated episodes, or a whole versus a part with different attributes. "
            "Ask only when the user's wording leaves a real choice between interpretations. "
            "An explicit distinguishing action, property, time or scope usually resolves it. "
            "Lack of visibility alone is not ambiguity. Do not answer, guess the user's intention, or "
            "reveal the requested attribute in a follow-up. Ask a single neutral question about the "
            "distinguishing context if needed. Return JSON only:\n"
            '{"ask": true or false, "reason": "short visual grounds", "followup": "one question or empty"}'
        )
        record = self.inspect(question, prompt, times)
        ask, parsed = parse_followup(record["result"])
        return ask, {
            "raw": record["raw"],
            "parsed": parsed,
            "times": record["times"],
            "input_tokens": int(record.get("input_tokens", 0)),
            "output_tokens": int(record.get("output_tokens", 0)),
            "latency_ms": int(record.get("latency_ms", 0)),
        }

    def clarify_grounded(self, question: PublicGroundVQAQuestion) -> tuple[str | None, dict[str, Any]]:
        times = self.timeline.sample_uniform(self.timeline.start, question.query_time, 24)
        prompt = (
            "Step 1: List distinct candidate episodes or objects up to current time that could match the question, with [start_sec, end_sec] from the visible timestamps.\n"
            "Step 2: Check whether the user's question ALREADY distinguishes one unique candidate (via an explicit timestamp like 2:24, color, order word like first/last/earlier/later, specific object, or specific action).\n"
            "Only ask for clarification if TWO OR MORE distinct plausible candidates remain ambiguous AFTER applying all constraints in the question.\n"
            "Return JSON only:\n"
            '{"candidates": [{"id": "c1", "desc": "short", "start_sec": 0.0, "end_sec": 10.0}], "ambiguous_after_constraints": true or false, "followup": "one neutral question or empty"}'
        )
        record = self.inspect(question, prompt, times, side=512, limit=450)
        parsed = record["result"]
        cands = _parse_candidates(parsed, question.query_time)
        amb_flag = bool(parsed.get("ambiguous_after_constraints"))
        followup = str(parsed.get("followup") or "").strip()
        if not amb_flag or not followup or len(cands) < 2:
            ask = None
        else:
            ask = followup
        return ask, {
            "raw": record["raw"],
            "parsed": parsed,
            "candidates": cands,
            "times": record["times"],
            "input_tokens": int(record.get("input_tokens", 0)),
            "output_tokens": int(record.get("output_tokens", 0)),
            "latency_ms": int(record.get("latency_ms", 0)),
        }

    def locate_count(self, question: PublicGroundVQAQuestion) -> tuple[tuple[float, float], dict[str, Any]]:
        times = self.timeline.sample_uniform(self.timeline.start, question.query_time, 24)
        prompt = (
            "Find the most recent relevant time interval [start_sec, end_sec] before query time for this counting question. "
            'Return JSON only: {"start_sec": number, "end_sec": number, "reason": "short summary"}.'
        )
        record = self.inspect(question, prompt, times)
        parsed = record["result"]
        start_sec = max(self.timeline.start, min(question.query_time, float(parsed.get("start_sec", max(0.0, question.query_time - 45.0)))))
        end_sec = max(start_sec, min(question.query_time, float(parsed.get("end_sec", question.query_time))))
        return (round(start_sec, 3), round(end_sec, 3)), parsed

    def count_events(
        self,
        question: PublicGroundVQAQuestion,
        bounds: tuple[float, float],
        count: int = 32,
    ) -> dict[str, Any]:
        times = select_interval(self.timeline, question.query_time, bounds, count=count)
        prompt = (
            "Identify distinct completed events matching the question. Do not double count the same movement. "
            'Return JSON only: {"event_frames": [int], "needs_review": true/false, "reason": "short"}.'
        )
        record = self.inspect(question, prompt, times)
        parsed = record["result"]
        events = unique_events(parsed.get("event_frames", []))
        valid_refs = all(0 <= idx < len(times) for idx in events)
        return {
            "bounds": list(bounds),
            "times": times,
            "events": events,
            "count": len(events),
            "invalid_refs": not valid_refs,
            "needs_review": bool(parsed.get("needs_review", not valid_refs)),
            "result": parsed,
        }
