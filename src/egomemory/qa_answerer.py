from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import time
from typing import Any

from .strategies import EvidenceSelection
from .evidence_verifier import EvidenceCard, QwenEvidenceVerifier
from .time_utils import format_clock
from .video_reader import VideoTimeline
from .vlm_client import VisionLanguageClient, _data_url, _retry_delay, _retryable


ANSWER_PROMPT_VERSION = "ac_shared_answer_v3_relation_aware"


SYSTEM_PROMPT = """You answer questions about an egocentric video using only the supplied evidence.
The evidence is strictly historical relative to the question time. Do not infer unseen actions,
do not use outside knowledge, and do not treat a transcript as visual proof when the question
requires visual evidence. Return one JSON object and no markdown."""


@dataclass(frozen=True)
class AnswerResult:
    answer: str
    reason: str
    evidence_ids: list[str]
    raw_response: str
    latency_ms: int
    input_tokens: int | None
    output_tokens: int | None
    cache_hit: bool


def _parse_answer(text: str) -> tuple[str, str, list[str]]:
    start, end = text.find("{"), text.rfind("}")
    if start >= 0 and end > start:
        try:
            value = json.loads(text[start : end + 1])
            answer = str(value.get("answer") or "").upper()
            if answer not in {"A", "B", "C", "D"}:
                answer = "UNKNOWN"
            ids = value.get("evidence_ids")
            if not isinstance(ids, list):
                ids = []
            return answer, str(value.get("reason") or ""), [str(item) for item in ids]
        except json.JSONDecodeError:
            pass
    stripped = text.strip().upper()
    for letter in "ABCD":
        if stripped == letter:
            return letter, "", []
    # Recover a valid choice from a response truncated after the answer field.
    match = re.search(r'["\']?answer["\']?\s*:\s*["\']?([ABCD])\b', text, re.IGNORECASE)
    if match:
        return match.group(1).upper(), text, []
    match = re.search(r"\b(?:answer|option|choice)\s*(?:is|:)?\s*([ABCD])\b", text, re.IGNORECASE)
    if match:
        return match.group(1).upper(), text, []
    return "UNKNOWN", text, []


def _question_prompt(item: dict[str, Any], evidence_text: str) -> str:
    choice_lines = []
    for letter in "abcd":
        line = f"{letter.upper()}. {item[f'choice_{letter}']}"
        chinese = str(item.get(f"choice_{letter}_chinese", "")).strip()
        if chinese:
            line += f" / {chinese}"
        choice_lines.append(line)
    choices = "\n".join(choice_lines)
    query_time = item["query_time"]
    return f"""Use only the supplied evidence to answer this four-choice question.
You must select the best-supported option A, B, C, or D even when evidence is incomplete.
First identify the factual answer, then map that fact to the option text exactly. Return
one compact JSON object and stop immediately after it:
{{"answer":"A|B|C|D","answer_text":"chosen option text","reason":"one short evidence-grounded sentence","evidence_ids":["..."]}}

For action questions, prioritize observed motion and state changes over objects that are merely
present in a frame. For before/after questions, preserve temporal order. For count questions,
inspect the ordered evidence frames and count completed actions/items; do not convert an unknown
count into a confident visual claim. Treat evidence-card facts as leads and verify them against
the supplied frames and timestamped memory.

Question time: {query_time['date']} {query_time['time']}
Current context: {item.get('trigger', '')} / {item.get('trigger_chinese', '')}
Question: {item['question']} / {item.get('question_chinese', '')}
Choices:
{choices}

Timestamped evidence:
{evidence_text or '[images are supplied below]'}
"""


class QwenACAnswerer:
    """One fixed Qwen3-VL answerer and prompt shared by M0/M1/M2/M2+."""

    def __init__(
        self,
        cache_dir: str | Path,
        provider: str = "siliconflow",
        model: str = "Qwen/Qwen3-VL-8B-Instruct",
        image_max_side: int = 512,
        retries: int = 3,
        frames_per_clip: int = 8,
        verify_evidence: bool = True,
    ):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.client = VisionLanguageClient(
            provider=provider,
            model=model,
            max_tokens=240,
            retries=retries,
            image_max_side=image_max_side,
        )
        if frames_per_clip < 1:
            raise ValueError("frames_per_clip must be positive")
        self.frames_per_clip = frames_per_clip
        self.verifier = (
            QwenEvidenceVerifier(self.client, self.cache_dir / "evidence_cards")
            if verify_evidence
            else None
        )

    def _sample_clip_frames(self, frames: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if len(frames) <= self.frames_per_clip:
            return frames
        last = len(frames) - 1
        indices = {
            round(index * last / (self.frames_per_clip - 1))
            for index in range(self.frames_per_clip)
        } if self.frames_per_clip > 1 else {last // 2}
        return [frames[index] for index in sorted(indices)]

    def _frames(
        self,
        selection: EvidenceSelection,
        timeline: VideoTimeline,
        evidence_cards: list[EvidenceCard] | None = None,
    ) -> list[tuple[str, float]]:
        if selection.evidence_bundle is not None:
            values = []
            cards = {card.clip_id: card for card in (evidence_cards or [])}
            any_relevant = any(card.relevant for card in cards.values())
            for clip in selection.evidence_bundle.clips:
                card = cards.get(clip.clip_id)
                if any_relevant and card is not None and not card.relevant:
                    continue
                selected_frames = clip.evidence_frames
                if card is not None and card.frame_ids:
                    selected_ids = set(card.frame_ids)
                    indices = {
                        index
                        for index, frame in enumerate(selected_frames)
                        if str(frame.get("frame_id")) in selected_ids
                    }
                    expanded = {
                        neighbor
                        for index in indices
                        for neighbor in (index - 1, index, index + 1)
                        if 0 <= neighbor < len(selected_frames)
                    }
                    selected_frames = [selected_frames[index] for index in sorted(expanded)]
                for frame in self._sample_clip_frames(selected_frames):
                    if frame.get("timestamp") is not None:
                        values.append(
                            (f"{clip.clip_id}:{frame.get('frame_id', 'frame')}", float(frame["timestamp"]))
                        )
            return values
        return [
            (f"frame_{index:03d}", timestamp)
            for index, timestamp in enumerate(selection.point_timestamps)
        ]

    def answer(
        self,
        item: dict[str, Any],
        selection: EvidenceSelection,
        timeline: VideoTimeline,
    ) -> AnswerResult:
        evidence_text = (
            selection.evidence_bundle.to_prompt_text()
            if selection.evidence_bundle is not None
            else "\n".join(
                f"[{frame_id}] {format_clock(timestamp)}"
                for frame_id, timestamp in self._frames(selection, timeline)
            )
        )
        evidence_cards = (
            self.verifier.verify_all(item["question"], selection.evidence_bundle.clips)
            if self.verifier is not None and selection.evidence_bundle is not None
            else []
        )
        if evidence_cards:
            cards_text = "\n".join(card.to_prompt_text() for card in evidence_cards)
            evidence_text = f"Evidence cards:\n{cards_text}\n\nRetrieved clip memory:\n{evidence_text}"
        prompt = _question_prompt(item, evidence_text)
        frames = self._frames(selection, timeline, evidence_cards)
        verification_latency = sum(card.latency_ms for card in evidence_cards)
        verification_input = sum(card.input_tokens for card in evidence_cards)
        verification_output = sum(card.output_tokens for card in evidence_cards)
        cache_key = json.dumps(
            {
                "prompt_version": ANSWER_PROMPT_VERSION,
                "model": self.client.model,
                "question_id": item["ID"],
                "prompt": prompt,
                "frames": frames,
                "image_max_side": self.client.image_max_side,
            },
            sort_keys=True,
            ensure_ascii=False,
        )
        digest = hashlib.sha256(cache_key.encode("utf-8")).hexdigest()[:24]
        cache_path = self.cache_dir / f"q{item['ID']}_{digest}.json"
        if cache_path.exists():
            value = json.loads(cache_path.read_text(encoding="utf-8"))
            return AnswerResult(**value, cache_hit=True)
        content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
        for frame_id, timestamp in frames:
            content.append(
                {"type": "text", "text": f"evidence_frame={frame_id}; time={format_clock(timestamp)}"}
            )
            content.append(
                {
                    "type": "image_url",
                    "image_url": {
                        "url": _data_url(
                            timeline.read_frame(timestamp),
                            max_side=self.client.image_max_side,
                        )
                    },
                }
            )
        last_error: Exception | None = None
        for attempt in range(self.client.retries):
            started = time.perf_counter()
            try:
                response = self.client.client.chat.completions.create(
                    model=self.client.model,
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": content},
                    ],
                    temperature=0,
                    max_tokens=240,
                )
                latency_ms = round((time.perf_counter() - started) * 1000)
                raw = response.choices[0].message.content or ""
                answer, reason, ids = _parse_answer(raw)
                usage = response.usage
                value = {
                    "answer": answer,
                    "reason": reason,
                    "evidence_ids": ids,
                    "raw_response": raw,
                    "latency_ms": latency_ms + verification_latency,
                    "input_tokens": int(getattr(usage, "prompt_tokens", 0) or 0)
                    + verification_input,
                    "output_tokens": int(getattr(usage, "completion_tokens", 0) or 0)
                    + verification_output,
                }
                cache_path.write_text(
                    json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8"
                )
                return AnswerResult(**value, cache_hit=False)
            except Exception as error:
                last_error = error
                if attempt + 1 < self.client.retries and _retryable(error):
                    time.sleep(_retry_delay(error, attempt))
                else:
                    break
        raise RuntimeError(
            f"Answer generation failed after {self.client.retries} attempts: {last_error}"
        ) from last_error

