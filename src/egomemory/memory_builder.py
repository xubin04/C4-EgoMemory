from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
from typing import Any

from .srt_memory import Cue
from .time_utils import format_clock
from .video_reader import VideoTimeline
from .vlm_client import PROMPT_VERSION, VisionLanguageClient


@dataclass(frozen=True)
class MemoryWindow:
    observation_id: str
    video_id: str
    start_time: float
    end_time: float


def windows_for_timeline(timeline: VideoTimeline, video_id: str, seconds: float = 6.0):
    start = timeline.start
    index = 0
    while start < timeline.end:
        end = min(start + seconds, timeline.end)
        if end - start >= 1.0:
            yield MemoryWindow(
                observation_id=f"{video_id}_w{index:04d}",
                video_id=video_id,
                start_time=start,
                end_time=end,
            )
        start += seconds
        index += 1


def containing_window(windows: list[MemoryWindow], timestamp: float) -> MemoryWindow:
    for window in windows:
        if window.start_time <= timestamp < window.end_time:
            return window
    raise IndexError(f"No memory window contains {timestamp}")


def aligned_cues(cues: list[Cue], window: MemoryWindow) -> list[Cue]:
    return [
        cue for cue in cues if cue.start < window.end_time and cue.end > window.start_time
    ]


def aligned_caption_context(cues: list[Cue], window: MemoryWindow, max_chars: int = 2200) -> str:
    relevant = aligned_cues(cues, window)
    lines = [
        f"[{format_clock(cue.start)}-{format_clock(cue.end)}][{cue.source}] {cue.text}"
        for cue in relevant
    ]
    return "\n".join(lines)[:max_chars]


def normalize_observation(
    data: dict[str, Any], valid_frames: set[str] | None = None
) -> dict[str, Any]:
    normalized = dict(data)
    list_fields = (
        "people",
        "objects",
        "actions",
        "visible_text",
        "audio_facts",
        "uncertainties",
    )
    for field in list_fields:
        if not isinstance(normalized.get(field), list):
            normalized[field] = []
    normalized["scene_summary"] = str(normalized.get("scene_summary") or "")
    normalized["no_change"] = bool(normalized.get("no_change", False))
    valid_frames = valid_frames or {"f0", "f1", "f2"}
    for field in ("people", "objects", "actions", "visible_text"):
        cleaned = []
        for item in normalized[field]:
            if not isinstance(item, dict):
                continue
            item = dict(item)
            evidence = item.get("visible_in", [])
            if not isinstance(evidence, list):
                evidence = []
            item["visible_in"] = [value for value in evidence if value in valid_frames]
            try:
                confidence = float(item.get("confidence", 0.0))
            except (TypeError, ValueError):
                confidence = 0.0
            item["confidence"] = max(0.0, min(1.0, confidence))
            cleaned.append(item)
        normalized[field] = cleaned
    return normalized


class MemoryBuilder:
    def __init__(
        self,
        timeline: VideoTimeline,
        cues: list[Cue],
        client: VisionLanguageClient,
        cache_dir: str | Path,
        include_captions: bool = True,
        frame_count: int = 3,
    ):
        self.timeline = timeline
        self.cues = cues
        self.client = client
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.include_captions = include_captions
        if frame_count < 2:
            raise ValueError("frame_count must be at least 2")
        self.frame_count = frame_count

    def _cache_path(self, window: MemoryWindow) -> Path:
        key_data = {
            "id": window.observation_id,
            "start": window.start_time,
            "end": window.end_time,
            "model": self.client.model,
            "provider": self.client.provider,
            "prompt": PROMPT_VERSION,
            "captions": self.include_captions,
        }
        # Preserve compatibility with the original three-frame pilot cache.
        if self.frame_count != 3:
            key_data["frame_count"] = self.frame_count
        if self.client.image_max_side != 768:
            key_data["image_max_side"] = self.client.image_max_side
        key = json.dumps(key_data, sort_keys=True)
        digest = hashlib.sha256(key.encode()).hexdigest()[:16]
        return self.cache_dir / f"{window.observation_id}_{digest}.json"

    def _frame_times(self, window: MemoryWindow) -> list[float]:
        margin = min(0.08, (window.end_time - window.start_time) / 20)
        first = window.start_time + margin
        last = window.end_time - margin
        if self.frame_count == 2:
            return [first, last]
        step = (last - first) / (self.frame_count - 1)
        return [first + index * step for index in range(self.frame_count)]

    def _caption_facts(self, window: MemoryWindow) -> list[dict[str, Any]]:
        facts = []
        for cue in aligned_cues(self.cues, window):
            text = cue.text.strip()
            speaker = "unknown"
            content = text
            if cue.source == "dense_caption":
                speaker_match = re.search(r"([A-Za-z][A-Za-z .'-]{0,29}):", text[:80])
                if speaker_match:
                    speaker = speaker_match.group(1).strip()
                    content = text[speaker_match.end() :].strip()
            facts.append(
                {
                    "speaker": speaker,
                    "content": content,
                    "start_time": cue.start,
                    "end_time": cue.end,
                    "source": cue.source,
                    "confidence": 1.0,
                }
            )
        return facts

    def _postprocess(self, record: dict[str, Any], window: MemoryWindow) -> dict[str, Any]:
        observation = record.get("observation", {})
        model_audio = observation.get("audio_facts", [])
        if model_audio and "model_audio_facts" not in observation:
            observation["model_audio_facts"] = model_audio
        if self.include_captions:
            observation["audio_facts"] = self._caption_facts(window)
        record["observation"] = observation
        record["frame_count"] = self.frame_count
        record["image_max_side"] = self.client.image_max_side
        return record

    def build(self, window: MemoryWindow) -> dict[str, Any]:
        cache_path = self._cache_path(window)
        if cache_path.exists():
            record = json.loads(cache_path.read_text(encoding="utf-8"))
            if record.get("status") == "ok":
                record["cache_hit"] = True
                return self._postprocess(record, window)
            # Error records are diagnostic only; retry them on the next run.
        frame_times = self._frame_times(window)
        frames = [
            (f"f{index}", format_clock(timestamp), self.timeline.read_frame(timestamp))
            for index, timestamp in enumerate(frame_times)
        ]
        context = aligned_caption_context(self.cues, window) if self.include_captions else ""
        try:
            result = self.client.extract(frames, context)
            observation = normalize_observation(
                result.data, {frame_id for frame_id, _, _ in frames}
            )
            status = "ok"
            error = None
            raw_response = result.raw_text
            model = result.model
            latency_ms = result.latency_ms
            input_tokens = result.input_tokens
            output_tokens = result.output_tokens
        except Exception as exc:
            observation = normalize_observation(
                {}, {frame_id for frame_id, _, _ in frames}
            )
            status = "error"
            error = f"{type(exc).__name__}: {exc}"
            raw_response = ""
            model = self.client.model
            latency_ms = None
            input_tokens = None
            output_tokens = None
        record = {
            "observation_id": window.observation_id,
            "video_id": window.video_id,
            "start_time": window.start_time,
            "end_time": window.end_time,
            "frame_times": frame_times,
            "caption_context": context,
            "prompt_version": PROMPT_VERSION,
            "provider": self.client.provider,
            "model": model,
            "status": status,
            "error": error,
            "latency_ms": latency_ms,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "cache_hit": False,
            "observation": observation,
            "raw_response": raw_response,
        }
        cache_path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        return self._postprocess(record, window)

