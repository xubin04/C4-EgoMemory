"""Visual review, ambiguity clarification, and guarded counting pilot logic."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any, Sequence

import cv2
from openai import OpenAI

from .datasets import PublicGroundVQAQuestion
from .video import VideoTimeline, format_clock
from .vlm import _retry_delay, _retryable, parse_json_object

_COUNT_PATTERN = re.compile(
    r"\b(how many|number of|count)\b|\btimes\b(?:\s+did\s+i|\s+have\s+i)?",
    re.IGNORECASE,
)

_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "before", "did", "do", "does", "for",
    "from", "had", "has", "have", "how", "i", "in", "into", "is", "it", "many",
    "my", "of", "on", "or", "that", "the", "this", "to", "was", "were", "what",
    "when", "where", "which", "who", "with",
}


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
    ask_flag = bool(payload.get("ambiguous") or payload.get("ask") or payload.get("followup"))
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
    if not proposed or not proposed.strip():
        return None
    q_lower = question.lower()
    if re.search(r"\b(the object|the item|it|this|that|something)\b", q_lower):
        return proposed.strip()
    return None


def clarified_input(question: PublicGroundVQAQuestion, reply: str) -> PublicGroundVQAQuestion:
    clarification = reply.strip()
    if not clarification:
        return question
    updated = f"{question.question} (Clarification: {clarification})"
    return PublicGroundVQAQuestion(
        question_id=question.question_id,
        split=question.split,
        video_id=question.video_id,
        video_path=question.video_path,
        duration=question.duration,
        query_time=question.query_time,
        question=updated,
        choices=question.choices,
    )


def same_intent(original: str, rewritten: str) -> bool:
    orig_tokens = {
        tok for tok in re.findall(r"[a-z0-9]+", original.lower()) if tok not in _STOPWORDS
    }
    new_tokens = {
        tok for tok in re.findall(r"[a-z0-9]+", rewritten.lower()) if tok not in _STOPWORDS
    }
    if not orig_tokens:
        return bool(new_tokens)
    overlap = len(orig_tokens & new_tokens)
    return overlap >= max(1, len(orig_tokens) // 2)


class VisualReview:
    """Cached SiliconFlow VLM helper for ambiguity clarification and event counting."""

    def __init__(
        self,
        timeline: VideoTimeline,
        cache_dir: Path,
        provider: str = "siliconflow",
        model: str = "Qwen/Qwen3-VL-8B-Instruct",
    ) -> None:
        self.timeline = timeline
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.provider = provider
        self.model = model
        self._client: OpenAI | None = None

    def _get_client(self) -> OpenAI:
        if self._client is None:
            api_key = os.environ.get("SILICONFLOW_API_KEY", "").strip()
            if not api_key:
                raise RuntimeError("Missing SILICONFLOW_API_KEY for VisualReview")
            self._client = OpenAI(api_key=api_key, base_url="https://api.siliconflow.cn/v1")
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
                import time

                time.sleep(_retry_delay(attempt))
        raw = response.choices[0].message.content or "{}"
        parsed = parse_json_object(raw)
        record = {
            "question_id": question.question_id,
            "times": safe_times,
            "raw": raw,
            "result": parsed,
            "cache_hit": False,
        }
        cache_path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        return record

    def clarify(self, question: PublicGroundVQAQuestion) -> tuple[str | None, dict[str, Any]]:
        times = self.timeline.sample_uniform(self.timeline.start, question.query_time, 16)
        prompt = (
            "Decide whether this first-person question has an ambiguous object or target reference "
            "given the history up to query time. Return JSON only: "
            '{"ambiguous": true/false, "clarification_question": "short question or empty"}.'
        )
        record = self.inspect(question, prompt, times)
        ask, parsed = parse_followup(record["result"])
        return ask, {"raw": record["raw"], "parsed": parsed, "times": record["times"]}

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
