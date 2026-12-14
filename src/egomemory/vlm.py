"""VLM client, JSON parsing, query rewriting, evidence cards, and QA answering."""

from __future__ import annotations

import base64
from dataclasses import dataclass, field
import hashlib
import json
import os
from pathlib import Path
import re
import time
from typing import Any, Sequence

import cv2
import numpy as np
from openai import OpenAI

from .video import VideoTimeline, format_clock

PROMPT_VERSION = "vlm-obs-v1"
CLIP_PROMPT_VERSION = "egogpt-clip-v1"
QUERY_REWRITE_PROMPT_VERSION = "egorag-rewrite-v1"
ANSWER_PROMPT_VERSION = "ac-answer-v2"
EVIDENCE_PROMPT_VERSION = "evidence-card-v1"

SYSTEM_PROMPT = (
    "You extract concise, factual first-person egocentric memory observations from video frames. "
    "Return valid JSON only."
)
OBSERVATION_PROMPT = (
    "Summarize the visible activity, objects interacted with, location, and state changes "
    'between {start} and {end}. Return JSON: {{"summary": str, "entities": [str], '
    '"events": [str], "state_changes": [str], "location": str}}.'
)
CLIP_SYSTEM_PROMPT = (
    "Imagine you are the character wearing the camera. Describe from a first-person perspective "
    "what you see and do across the clip, grounded strictly in visual and transcript evidence. "
    "Return JSON only."
)
CLIP_CAPTION_PROMPT = (
    "Clip [{start} -> {end}]. Transcript cues: {cues}\n"
    'Return JSON: {{"caption": str, "structured_memory": [str], "entities": [str], '
    '"events": [str], "state_changes": [str]}}.'
)
_ANSWER_SYSTEM_PROMPT = (
    "You answer first-person egocentric multiple-choice questions strictly using the supplied evidence "
    "recorded up to query time. Never fabricate unseen details. Return valid JSON only."
)


def _retryable(exc: Exception) -> bool:
    status = getattr(exc, "status_code", None)
    if status in (408, 429, 500, 502, 503, 504):
        return True
    text = f"{type(exc).__name__}: {exc}".lower()
    return any(tok in text for tok in ("rate limit", "429", "timeout", "timed out", "connection"))


def _retry_delay(attempt: int) -> float:
    return min(20.0, float(1.5 * (2**attempt)))


def _data_url(image: np.ndarray, max_side: int = 768) -> str:
    h, w = image.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    resized = image
    if scale < 1.0:
        resized = cv2.resize(image, (max(1, int(w * scale)), max(1, int(h * scale))))
    ok, buf = cv2.imencode(".jpg", resized, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    if not ok:
        raise RuntimeError("Failed to encode image as JPEG")
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def parse_json_object(raw: str) -> dict[str, Any]:
    text = str(raw or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.DOTALL).strip()
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if match:
        try:
            parsed = json.loads(match.group(0))
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass
    return {"raw": text}


@dataclass
class VLMResult:
    payload: dict[str, Any]
    raw_text: str
    cache_hit: bool = False
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: int = 0


def _make_client(provider: str, base_url: str | None = None, api_key: str | None = None) -> OpenAI:
    resolved_url = (
        base_url
        or os.environ.get("OPENAI_BASE_URL", "").strip()
        or ("https://api.siliconflow.cn/v1" if provider == "siliconflow" else None)
    )
    if api_key:
        resolved_key = api_key
    elif provider in ("local", "vllm"):
        resolved_key = os.environ.get("OPENAI_API_KEY", "").strip() or "EMPTY"
    elif provider == "siliconflow":
        resolved_key = os.environ.get("SILICONFLOW_API_KEY", "").strip()
        if not resolved_key and resolved_url and resolved_url != "https://api.siliconflow.cn/v1":
            resolved_key = os.environ.get("OPENAI_API_KEY", "").strip() or "EMPTY"
    else:
        resolved_key = os.environ.get("OPENAI_API_KEY") or os.environ.get("SILICONFLOW_API_KEY", "")
        if not resolved_key and resolved_url and resolved_url.startswith(("http://127.0.0.1", "http://localhost")):
            resolved_key = "EMPTY"
    if not resolved_key:
        raise RuntimeError(f"Missing API key for provider {provider!r}")
    return OpenAI(api_key=resolved_key, base_url=resolved_url, timeout=180.0)


class VisionLanguageClient:
    """OpenAI-compatible VLM wrapper for observation extraction and clip captioning."""

    def __init__(
        self,
        provider: str = "siliconflow",
        model: str = "Qwen/Qwen3-VL-8B-Instruct",
        base_url: str | None = None,
        api_key: str | None = None,
        max_tokens: int = 1200,
        image_max_side: int = 768,
        client: OpenAI | None = None,
    ) -> None:
        self.provider = provider
        self.model = model
        self.base_url = base_url
        self.api_key = api_key
        self.max_tokens = max_tokens
        self.image_max_side = image_max_side
        self._client = client

    def _get_client(self) -> OpenAI:
        if self._client is None:
            self._client = _make_client(self.provider, self.base_url, self.api_key)
        return self._client

    def _complete_messages(
        self,
        messages: list[dict[str, Any]],
        max_tokens: int | None = None,
    ) -> tuple[str, int, int, int]:
        client = self._get_client()
        started = time.perf_counter()
        response = None
        for attempt in range(4):
            try:
                response = client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    max_tokens=max_tokens or self.max_tokens,
                    temperature=0.0,
                )
                break
            except Exception as exc:
                if not _retryable(exc) or attempt == 3:
                    raise
                time.sleep(_retry_delay(attempt))
        latency_ms = round((time.perf_counter() - started) * 1000)
        raw = response.choices[0].message.content or "{}"
        usage = getattr(response, "usage", None)
        in_tok = int(getattr(usage, "prompt_tokens", 0) or 0)
        out_tok = int(getattr(usage, "completion_tokens", 0) or 0)
        return raw, in_tok, out_tok, latency_ms

    def extract(
        self,
        frames: Sequence[tuple[float, np.ndarray]],
        start_time: float,
        end_time: float,
    ) -> VLMResult:
        content: list[dict[str, Any]] = [
            {
                "type": "text",
                "text": OBSERVATION_PROMPT.format(
                    start=format_clock(start_time), end=format_clock(end_time)
                ),
            }
        ]
        for ts, image in frames:
            content.append({"type": "text", "text": f"Timestamp {format_clock(ts)}"})
            content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": _data_url(image, self.image_max_side), "detail": "low"},
                }
            )
        raw, in_tok, out_tok, latency_ms = self._complete_messages(
            [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": content}]
        )
        return VLMResult(
            payload=parse_json_object(raw),
            raw_text=raw,
            input_tokens=in_tok,
            output_tokens=out_tok,
            latency_ms=latency_ms,
        )

    def caption_clip(
        self,
        frames: Sequence[tuple[float, np.ndarray]],
        start_time: float,
        end_time: float,
        cues_text: str = "",
    ) -> VLMResult:
        content: list[dict[str, Any]] = [
            {
                "type": "text",
                "text": CLIP_CAPTION_PROMPT.format(
                    start=format_clock(start_time),
                    end=format_clock(end_time),
                    cues=cues_text or "None",
                ),
            }
        ]
        for ts, image in frames:
            content.append({"type": "text", "text": f"Frame @ {format_clock(ts)}"})
            content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": _data_url(image, self.image_max_side), "detail": "low"},
                }
            )
        raw, in_tok, out_tok, latency_ms = self._complete_messages(
            [{"role": "system", "content": CLIP_SYSTEM_PROMPT}, {"role": "user", "content": content}]
        )
        return VLMResult(
            payload=parse_json_object(raw),
            raw_text=raw,
            input_tokens=in_tok,
            output_tokens=out_tok,
            latency_ms=latency_ms,
        )


@dataclass(frozen=True)
class QueryRewriteResult:
    original_query: str
    rewritten_queries: list[str]
    cache_hit: bool = False
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: int = 0


class EgoRAGQueryRewriter:
    """Cached query rewriter generating search-friendly paraphrases."""

    def __init__(
        self,
        cache_dir: Path,
        provider: str = "siliconflow",
        model: str = "Qwen/Qwen3-VL-8B-Instruct",
        base_url: str | None = None,
        client: OpenAI | None = None,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.provider = provider
        self.model = model
        self.base_url = base_url
        self.image_max_side = 512
        self._client = client

    def rewrite(self, query: str) -> QueryRewriteResult:
        key_raw = json.dumps(
            {"v": QUERY_REWRITE_PROMPT_VERSION, "model": self.model, "query": query},
            sort_keys=True,
        )
        key = hashlib.sha256(key_raw.encode("utf-8")).hexdigest()[:20]
        cache_path = self.cache_dir / f"{key}.json"
        if cache_path.exists():
            data = json.loads(cache_path.read_text(encoding="utf-8"))
            return QueryRewriteResult(
                original_query=query,
                rewritten_queries=list(data.get("rewritten_queries", [query])),
                cache_hit=True,
                input_tokens=int(data.get("input_tokens", 0)),
                output_tokens=int(data.get("output_tokens", 0)),
                latency_ms=int(data.get("latency_ms", 0)),
            )

        client = self._client or _make_client(self.provider, self.base_url)
        started = time.perf_counter()
        prompt = (
            "Rewrite this egocentric video memory query into 2 concise search phrases naming concrete "
            f'objects, actions, and places. Return JSON: {{"queries": [str, ...]}}\nQuery: {query}'
        )
        resp = client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=160,
            temperature=0.0,
        )
        latency_ms = round((time.perf_counter() - started) * 1000)
        parsed = parse_json_object(resp.choices[0].message.content or "{}")
        queries = [str(q).strip() for q in parsed.get("queries", []) if str(q).strip()]
        if query not in queries:
            queries.insert(0, query)
        usage = getattr(resp, "usage", None)
        in_tok = int(getattr(usage, "prompt_tokens", 0) or 0)
        out_tok = int(getattr(usage, "completion_tokens", 0) or 0)
        cache_path.write_text(
            json.dumps(
                {
                    "rewritten_queries": queries,
                    "input_tokens": in_tok,
                    "output_tokens": out_tok,
                    "latency_ms": latency_ms,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        return QueryRewriteResult(
            original_query=query,
            rewritten_queries=queries,
            cache_hit=False,
            input_tokens=in_tok,
            output_tokens=out_tok,
            latency_ms=latency_ms,
        )


@dataclass(frozen=True)
class EvidenceCard:
    clip_id: str
    start_time: float
    end_time: float
    relevant: bool
    summary: str
    cache_hit: bool = False
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: int = 0


class QwenEvidenceVerifier:
    """Cached clip-level evidence card extractor."""

    def __init__(
        self,
        cache_dir: Path,
        provider: str = "siliconflow",
        model: str = "Qwen/Qwen3-VL-8B-Instruct",
        base_url: str | None = None,
        image_max_side: int = 512,
        client: OpenAI | None = None,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.provider = provider
        self.model = model
        self.base_url = base_url
        self.image_max_side = int(image_max_side)
        self._client = client

    def verify_clip(
        self,
        question: str,
        clip: Any,
        timeline: VideoTimeline | None = None,
    ) -> EvidenceCard:
        key_raw = json.dumps(
            {
                "v": EVIDENCE_PROMPT_VERSION,
                "model": self.model,
                "question": question,
                "clip_id": clip.clip_id,
                "start": clip.start_time,
                "end": clip.end_time,
            },
            sort_keys=True,
        )
        key = hashlib.sha256(key_raw.encode("utf-8")).hexdigest()[:20]
        cache_path = self.cache_dir / f"{key}.json"
        if cache_path.exists():
            data = json.loads(cache_path.read_text(encoding="utf-8"))
            return EvidenceCard(
                clip_id=clip.clip_id,
                start_time=float(clip.start_time),
                end_time=float(clip.end_time),
                relevant=bool(data.get("relevant", True)),
                summary=str(data.get("summary", clip.text)),
                cache_hit=True,
                input_tokens=int(data.get("input_tokens", 0)),
                output_tokens=int(data.get("output_tokens", 0)),
                latency_ms=int(data.get("latency_ms", 0)),
            )

        client = self._client or _make_client(self.provider, self.base_url)
        content: list[dict[str, Any]] = [
            {
                "type": "text",
                "text": (
                    f"Question: {question}\nClip [{format_clock(clip.start_time)} - "
                    f"{format_clock(clip.end_time)}]\nContext: {getattr(clip, 'text', '')}\n"
                    'Return JSON: {"relevant": bool, "summary": "concise factual card"}'
                ),
            }
        ]
        if timeline is not None:
            for ts in timeline.sample_uniform(float(clip.start_time), float(clip.end_time), 3):
                frame = timeline.read_frame(ts)
                content.append({"type": "image_url", "image_url": {"url": _data_url(frame, self.image_max_side), "detail": "low"}})
        started = time.perf_counter()
        resp = client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": content}],
            max_tokens=220,
            temperature=0.0,
        )
        latency_ms = round((time.perf_counter() - started) * 1000)
        parsed = parse_json_object(resp.choices[0].message.content or "{}")
        usage = getattr(resp, "usage", None)
        in_tok = int(getattr(usage, "prompt_tokens", 0) or 0)
        out_tok = int(getattr(usage, "completion_tokens", 0) or 0)
        card = EvidenceCard(
            clip_id=clip.clip_id,
            start_time=float(clip.start_time),
            end_time=float(clip.end_time),
            relevant=bool(parsed.get("relevant", True)),
            summary=str(parsed.get("summary") or getattr(clip, "text", "")),
            cache_hit=False,
            input_tokens=in_tok,
            output_tokens=out_tok,
            latency_ms=latency_ms,
        )
        cache_path.write_text(
            json.dumps(
                {
                    "relevant": card.relevant,
                    "summary": card.summary,
                    "input_tokens": in_tok,
                    "output_tokens": out_tok,
                    "latency_ms": latency_ms,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        return card


@dataclass(frozen=True)
class AnswerResult:
    answer: str
    reason: str
    evidence_ids: list[str] = field(default_factory=list)
    cache_hit: bool = False
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: int = 0
    raw_text: str = ""


def _parse_answer(raw: str) -> tuple[str, str]:
    parsed = parse_json_object(raw)
    ans = str(parsed.get("answer") or parsed.get("choice") or "").strip().upper()
    if ans in ("A", "B", "C", "D"):
        return ans, str(parsed.get("reason", ""))
    match = re.search(r"\b([ABCD])\b", str(raw or "").upper())
    return (match.group(1) if match else "INVALID"), str(parsed.get("reason") or raw or "")


def _question_prompt(
    item: dict[str, Any],
    evidence_lines: Sequence[str] = (),
) -> str:
    options = "\n".join(
        f"{letter.upper()}. {item.get(f'choice_{letter}', '')}" for letter in "abcd"
    )
    parts = [f"Question: {item.get('question', '')}", f"Choices:\n{options}"]
    if evidence_lines:
        parts.append("Retrieved Memory Evidence:\n" + "\n".join(evidence_lines))
    parts.append('Respond in JSON only: {"answer": "A"|"B"|"C"|"D", "reason": "short justification"}')
    return "\n\n".join(parts)


class QwenACAnswerer:
    """Cached multiple-choice VLM answerer with optional evidence verification."""

    def __init__(
        self,
        cache_dir: Path,
        provider: str = "siliconflow",
        model: str = "Qwen/Qwen3-VL-8B-Instruct",
        verify_evidence: bool = True,
        base_url: str | None = None,
        image_max_side: int = 512,
        client: OpenAI | None = None,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.provider = provider
        self.model = model
        self.verify_evidence = verify_evidence
        self.base_url = base_url
        self.image_max_side = int(image_max_side)
        self._client = client
        self._verifier = (
            QwenEvidenceVerifier(
                self.cache_dir / "evidence_cards",
                provider=provider,
                model=model,
                base_url=base_url,
                client=client,
            )
            if verify_evidence
            else None
        )

    def answer(
        self,
        item: dict[str, Any],
        selection: Any,
        timeline: VideoTimeline,
    ) -> AnswerResult:
        query_time = float(item["query_time"])
        points = [
            float(t)
            for t in getattr(selection, "point_timestamps", ())
            if timeline.start - 1e-6 <= t <= query_time + 1e-6
        ]
        bundle = getattr(selection, "evidence_bundle", None)
        clip_ids = [clip.clip_id for clip in getattr(bundle, "clips", ())] if bundle else []

        key_raw = json.dumps(
            {
                "v": ANSWER_PROMPT_VERSION,
                "model": self.model,
                "item": {k: item.get(k) for k in ("ID", "question", "choice_a", "choice_b", "choice_c", "choice_d")},
                "points": points,
                "clip_ids": clip_ids,
                "verify_evidence": self.verify_evidence, "image_max_side": self.image_max_side,
            },
            sort_keys=True,
        )
        key = hashlib.sha256(key_raw.encode("utf-8")).hexdigest()[:20]
        cache_path = self.cache_dir / f"{key}.json"
        if cache_path.exists():
            data = json.loads(cache_path.read_text(encoding="utf-8"))
            return AnswerResult(
                answer=str(data["answer"]),
                reason=str(data.get("reason", "")),
                evidence_ids=list(data.get("evidence_ids", clip_ids)),
                cache_hit=True,
                input_tokens=int(data.get("input_tokens", 0)),
                output_tokens=int(data.get("output_tokens", 0)),
                latency_ms=int(data.get("latency_ms", 0)),
                raw_text=str(data.get("raw_text", "")),
            )

        evidence_lines: list[str] = []
        extra_in = 0
        extra_out = 0
        extra_ms = 0
        if bundle is not None:
            for clip in getattr(bundle, "clips", ()):
                if self._verifier is not None:
                    card = self._verifier.verify_clip(str(item["question"]), clip, timeline=timeline)
                    extra_in += card.input_tokens
                    extra_out += card.output_tokens
                    extra_ms += card.latency_ms
                    evidence_lines.append(
                        f"[{clip.clip_id} {format_clock(clip.start_time)}-{format_clock(clip.end_time)}] {card.summary}"
                    )
                else:
                    evidence_lines.append(
                        f"[{clip.clip_id} {format_clock(clip.start_time)}-{format_clock(clip.end_time)}] {getattr(clip, 'text', '')}"
                    )

        content: list[dict[str, Any]] = [
            {"type": "text", "text": _question_prompt(item, evidence_lines)}
        ]
        for ts in points:
            frame = timeline.read_frame(ts)
            content.append({"type": "text", "text": f"Frame @ {format_clock(ts)}"})
            content.append({"type": "image_url", "image_url": {"url": _data_url(frame, 512), "detail": "low"}})

        client = self._client or _make_client(self.provider, self.base_url)
        started = time.perf_counter()
        response = None
        for attempt in range(4):
            try:
                response = client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": _ANSWER_SYSTEM_PROMPT},
                        {"role": "user", "content": content},
                    ],
                    max_tokens=300,
                    temperature=0.0,
                )
                break
            except Exception as exc:
                if not _retryable(exc) or attempt == 3:
                    raise
                time.sleep(_retry_delay(attempt))
        latency_ms = round((time.perf_counter() - started) * 1000) + extra_ms
        raw = response.choices[0].message.content or "{}"
        answer_letter, reason = _parse_answer(raw)
        usage = getattr(response, "usage", None)
        in_tok = int(getattr(usage, "prompt_tokens", 0) or 0) + extra_in
        out_tok = int(getattr(usage, "completion_tokens", 0) or 0) + extra_out
        result = AnswerResult(
            answer=answer_letter,
            reason=reason,
            evidence_ids=clip_ids,
            cache_hit=False,
            input_tokens=in_tok,
            output_tokens=out_tok,
            latency_ms=latency_ms,
            raw_text=raw,
        )
        cache_path.write_text(
            json.dumps(
                {
                    "answer": result.answer,
                    "reason": result.reason,
                    "evidence_ids": result.evidence_ids,
                    "input_tokens": result.input_tokens,
                    "output_tokens": result.output_tokens,
                    "latency_ms": result.latency_ms,
                    "raw_text": result.raw_text,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        return result
