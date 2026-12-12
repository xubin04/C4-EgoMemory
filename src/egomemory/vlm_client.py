from __future__ import annotations

import base64
from dataclasses import dataclass
import json
import os
import re
import time
from typing import Any

import cv2
from openai import OpenAI


PROMPT_VERSION = "b_observation_v2"
CLIP_PROMPT_VERSION = "egogpt_style_clip_v3_timestamped_compact"


def _retryable(error: Exception) -> bool:
    """Do not waste retries on credentials or permanently invalid requests."""
    return type(error).__name__ not in {
        "AuthenticationError",
        "PermissionDeniedError",
        "NotFoundError",
        "UnprocessableEntityError",
    }


def _retry_delay(error: Exception, attempt: int) -> float:
    """Respect provider back-pressure without sleeping indefinitely."""
    response = getattr(error, "response", None)
    headers = getattr(response, "headers", None)
    if headers is not None:
        value = headers.get("retry-after") or headers.get("Retry-After")
        try:
            return min(60.0, max(1.0, float(value)))
        except (TypeError, ValueError):
            pass
    return float(2**attempt)


SYSTEM_PROMPT = """You are a conservative memory extractor for egocentric video.
Use only the supplied chronological frames and optional aligned caption context.
Never invent an action between frames. A person leaving view does not prove that an
object moved. Dialogue speaker names do not identify a visible person unless the
context explicitly links that name to the visible action. Return valid JSON only."""


OBSERVATION_PROMPT = """Extract a timestamped observation for one six-second window.
Frame IDs and absolute clock times are provided before each image. Caption context can
support speech, names, and audio-only facts, but visual claims must cite visible frames.

Return this JSON object:
{
  "scene_summary": "short factual description",
  "people": [{"local_person_id":"p1","name":null,"description":"...","visible_in":["f0"],"confidence":0.0}],
  "objects": [{"local_object_id":"o1","label":"...","attributes":{"color":null,"material":null,"text":null,"other":[]},"location":"...","state":"...","visible_in":["f0"],"confidence":0.0}],
  "actions": [{"local_event_id":"e1","actor":"p1 or first-person wearer or unknown","action":"...","object":"o1 or text label or null","from_location":null,"to_location":null,"visible_in":["f0","f1"],"continuity":"new|ongoing|unknown","confidence":0.0}],
  "visible_text": [{"content":"...","location":"...","visible_in":["f0"],"confidence":0.0}],
  "audio_facts": [{"speaker":"... or unknown","content":"...","confidence":0.0}],
  "uncertainties": ["..."],
  "no_change": false
}

Rules:
- confidence must be between 0 and 1;
- use anonymous person IDs unless identity is directly supported;
- keep similar visible objects separate;
- describe only observable state changes; do not convert continuous visibility into repeated events;
- if evidence is insufficient, leave fields empty and record the uncertainty;
- do not include markdown fences or explanatory prose.
"""


CLIP_SYSTEM_PROMPT = """You are a conservative egocentric visual-audio captioner.
You are a Qwen3-VL substitute for the clip-captioning role in EgoButler, not the
original fine-tuned EgoGPT model. Describe only evidence in the chronological frames
and aligned original transcript. Keep visual and spoken evidence distinguishable.
Return valid JSON only."""


CLIP_CAPTION_PROMPT = """Create a timestamp-grounded first-person memory for this
approximately 30-second egocentric clip. Preserve people, small objects, actions,
locations, counts, before/after states, visible text, and speech. Use the supplied
frame IDs to localize every event. Do not invent identity or actions between frames.

Return exactly one JSON object with this schema:
{
  "caption": "compact chronological visual-audio description below 250 words",
  "segments": [
    {"segment_id":"s1", "start_frame":"f0", "end_frame":"f3", "text":"observable event"}
  ],
  "objects": [
    {"object_id":"o1", "label":"object", "attributes":"color/material/text",
     "location":"where it is", "state":"observable state", "frame_ids":["f0"]}
  ],
  "events": [
    {"event_id":"e1", "action":"verb phrase", "object":"object label",
     "from_location":null, "to_location":null, "count":null,
     "frame_ids":["f0","f1"]}
  ],
  "state_changes": [
    {"object":"object label", "before":"state/location", "after":"state/location",
     "frame_ids":["f0","f1"]}
  ],
  "uncertainties": ["..."]
}

Use only supplied frame IDs. Prefer an empty field over a guess. Count only directly
visible repeated actions. Keep visual facts and transcript-only facts distinguishable.
Be compact: at most 8 segments, 10 objects, 8 events, and 6 state changes. Do not
repeat the caption prose inside every field.
"""


@dataclass(frozen=True)
class VLMResult:
    data: dict[str, Any]
    raw_text: str
    model: str
    latency_ms: int
    input_tokens: int | None
    output_tokens: int | None


def _data_url(frame, max_side: int = 768, jpeg_quality: int = 82) -> str:
    height, width = frame.shape[:2]
    scale = min(1.0, max_side / max(height, width))
    if scale < 1:
        frame = cv2.resize(
            frame, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_AREA
        )
    ok, buffer = cv2.imencode(
        ".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality]
    )
    if not ok:
        raise OSError("Could not JPEG-encode frame")
    return "data:image/jpeg;base64," + base64.b64encode(buffer).decode("ascii")


def parse_json_object(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    start = cleaned.find("{")
    if start < 0:
        raise ValueError("Model response contains no JSON object")
    # Some compatible endpoints append a second JSON object or explanation even
    # when asked for JSON only. Decode the first complete object conservatively.
    value, _ = json.JSONDecoder().raw_decode(cleaned[start:])
    if not isinstance(value, dict):
        raise ValueError("Model response root is not an object")
    return value


class VisionLanguageClient:
    def __init__(
        self,
        provider: str = "siliconflow",
        model: str = "Qwen/Qwen3-VL-8B-Instruct",
        max_tokens: int = 2200,
        retries: int = 3,
        image_max_side: int = 768,
    ):
        self.provider = provider
        self.model = model
        self.max_tokens = max_tokens
        self.retries = retries
        self.image_max_side = image_max_side
        if provider == "siliconflow":
            api_key = os.environ.get("SILICONFLOW_API_KEY")
            base_url = "https://api.siliconflow.cn/v1"
        elif provider == "openrouter":
            api_key = os.environ.get("OPENROUTER_API_KEY")
            base_url = "https://openrouter.ai/api/v1"
        else:
            raise ValueError(f"Unsupported provider: {provider}")
        if not api_key:
            raise RuntimeError(f"Missing API key for provider {provider}")
        # Bound each network attempt; our outer retry loop records failures explicitly.
        self.client = OpenAI(api_key=api_key, base_url=base_url, timeout=75.0, max_retries=0)

    def extract(
        self,
        frames: list[tuple[str, str, Any]],
        caption_context: str = "",
    ) -> VLMResult:
        content: list[dict[str, Any]] = [
            {
                "type": "text",
                "text": OBSERVATION_PROMPT
                + "\nAligned caption context:\n"
                + (caption_context.strip() or "[none]"),
            }
        ]
        for frame_id, timestamp, frame in frames:
            content.append({"type": "text", "text": f"frame_id={frame_id}; time={timestamp}"})
            content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": _data_url(frame, max_side=self.image_max_side)},
                }
            )
        last_error: Exception | None = None
        for attempt in range(self.retries):
            started = time.perf_counter()
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": content},
                    ],
                    temperature=0,
                    max_tokens=self.max_tokens,
                )
                latency_ms = round((time.perf_counter() - started) * 1000)
                raw = response.choices[0].message.content or ""
                usage = response.usage
                return VLMResult(
                    data=parse_json_object(raw),
                    raw_text=raw,
                    model=response.model or self.model,
                    latency_ms=latency_ms,
                    input_tokens=getattr(usage, "prompt_tokens", None),
                    output_tokens=getattr(usage, "completion_tokens", None),
                )
            except Exception as error:  # retry network, rate limit and malformed JSON
                last_error = error
                if attempt + 1 < self.retries and _retryable(error):
                    time.sleep(_retry_delay(error, attempt))
                else:
                    break
        detail = (
            f"{type(last_error).__name__}: {last_error}" if last_error is not None else "unknown error"
        )
        raise RuntimeError(
            f"VLM extraction failed after {self.retries} attempts: {detail}"
        ) from last_error

    def caption_clip(
        self,
        frames: list[tuple[str, str, Any]],
        transcript: str = "",
    ) -> VLMResult:
        """Caption one native clip using Qwen3-VL as an EgoGPT-style substitute."""
        content: list[dict[str, Any]] = [
            {
                "type": "text",
                "text": CLIP_CAPTION_PROMPT
                + "\nAligned original transcript:\n"
                + (transcript.strip() or "[none]"),
            }
        ]
        for frame_id, timestamp, frame in frames:
            content.append({"type": "text", "text": f"frame_id={frame_id}; time={timestamp}"})
            content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": _data_url(frame, max_side=self.image_max_side)},
                }
            )
        last_error: Exception | None = None
        for attempt in range(self.retries):
            started = time.perf_counter()
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": CLIP_SYSTEM_PROMPT},
                        {"role": "user", "content": content},
                    ],
                    temperature=0,
                    max_tokens=min(self.max_tokens, 3500),
                )
                latency_ms = round((time.perf_counter() - started) * 1000)
                raw = response.choices[0].message.content or ""
                usage = response.usage
                return VLMResult(
                    data=parse_json_object(raw),
                    raw_text=raw,
                    model=response.model or self.model,
                    latency_ms=latency_ms,
                    input_tokens=getattr(usage, "prompt_tokens", None),
                    output_tokens=getattr(usage, "completion_tokens", None),
                )
            except Exception as error:
                last_error = error
                if attempt + 1 < self.retries and _retryable(error):
                    time.sleep(_retry_delay(error, attempt))
                else:
                    break
        detail = (
            f"{type(last_error).__name__}: {last_error}" if last_error is not None else "unknown error"
        )
        raise RuntimeError(
            f"Clip captioning failed after {self.retries} attempts: {detail}"
        ) from last_error

