from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import time
from typing import Any, Sequence

from .egorag import EvidenceClip
from .vlm_client import VisionLanguageClient, _retry_delay, _retryable, parse_json_object


EVIDENCE_PROMPT_VERSION = "egorag_evidence_card_v2_relation_aware"


@dataclass(frozen=True)
class EvidenceCard:
    clip_id: str
    relevant: bool
    evidence: str
    frame_ids: list[str]
    latency_ms: int
    input_tokens: int
    output_tokens: int
    cache_hit: bool

    def to_prompt_text(self) -> str:
        status = "relevant" if self.relevant else "not_relevant"
        frames = ",".join(self.frame_ids) or "none"
        return f"[{self.clip_id}] status={status}; frames={frames}; evidence={self.evidence}"


class QwenEvidenceVerifier:
    """Question-conditioned evidence cards matching EgoRAG's verification stage."""

    def __init__(self, client: VisionLanguageClient, cache_dir: str | Path):
        self.client = client
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _prompt(question: str, clip: EvidenceClip) -> str:
        return f"""Decide whether this timestamped egocentric clip contains evidence useful
for the question. Extract only directly supported facts; do not answer the multiple-choice
question and do not guess. If structured segments cite frame IDs, return only the frame IDs
that support the extracted fact.

Reason about the relation asked by the question, not just object co-occurrence:
- for put/place/pick-up questions, identify the object that actually moves and its source/destination;
  ignore objects that merely remain visible nearby;
- for before/after/last questions, preserve action order and state changes;
- for count questions, count distinct completed actions or distinct items across the frame sequence;
  report that the count is not visible when it cannot be verified;
- mention a visually confusable stationary object only when needed to rule it out.

Question: {question}
Clip: {clip.clip_id} {clip.date} {clip.start_time:.3f}-{clip.end_time:.3f}
Visual caption: {clip.visual_caption}
Original transcript: {clip.transcript or '[none]'}
Structured timestamped memory: {clip.structured_memory or '[none]'}

Return JSON only:
{{"relevant":true,"evidence":"short relation-aware factual evidence","frame_ids":["f0"]}}
Use false, an empty evidence string, and an empty frame list when the clip is irrelevant.
"""

    def verify(self, question: str, clip: EvidenceClip) -> EvidenceCard:
        prompt = self._prompt(question, clip)
        digest = hashlib.sha256(
            (EVIDENCE_PROMPT_VERSION + self.client.model + prompt).encode("utf-8")
        ).hexdigest()[:24]
        cache_path = self.cache_dir / f"{clip.clip_id}_{digest}.json"
        if cache_path.exists():
            value = json.loads(cache_path.read_text(encoding="utf-8"))
            return EvidenceCard(**value, cache_hit=True)

        last_error: Exception | None = None
        for attempt in range(self.client.retries):
            started = time.perf_counter()
            try:
                response = self.client.client.chat.completions.create(
                    model=self.client.model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0,
                    max_tokens=220,
                )
                parsed = parse_json_object(response.choices[0].message.content or "")
                valid_ids = {
                    str(item.get("frame_id"))
                    for item in clip.evidence_frames
                    if item.get("frame_id") is not None
                }
                frame_ids = [
                    str(item)
                    for item in parsed.get("frame_ids", [])
                    if str(item) in valid_ids
                ]
                usage = response.usage
                value: dict[str, Any] = {
                    "clip_id": clip.clip_id,
                    "relevant": bool(parsed.get("relevant")),
                    "evidence": str(parsed.get("evidence") or "").strip(),
                    "frame_ids": list(dict.fromkeys(frame_ids)),
                    "latency_ms": round((time.perf_counter() - started) * 1000),
                    "input_tokens": int(getattr(usage, "prompt_tokens", 0) or 0),
                    "output_tokens": int(getattr(usage, "completion_tokens", 0) or 0),
                }
                cache_path.write_text(
                    json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8"
                )
                return EvidenceCard(**value, cache_hit=False)
            except Exception as error:
                last_error = error
                if attempt + 1 < self.client.retries and _retryable(error):
                    time.sleep(_retry_delay(error, attempt))
                else:
                    break
        raise RuntimeError(f"Evidence verification failed: {last_error}") from last_error

    def verify_all(
        self, question: str, clips: Sequence[EvidenceClip]
    ) -> list[EvidenceCard]:
        return [self.verify(question, clip) for clip in clips]
