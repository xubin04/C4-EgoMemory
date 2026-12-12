from __future__ import annotations

from dataclasses import replace
import hashlib
import json
from pathlib import Path
from typing import Any

from .clip_index import ClipManifestEntry
from .memory_bank import ClipMemory
from .srt_memory import Cue
from .time_utils import format_clock
from .video_reader import VideoTimeline
from .vlm_client import CLIP_PROMPT_VERSION, VisionLanguageClient


def _normalized_id(value: Any) -> str:
    return "_".join(str(value or "").casefold().split())


def _aligned_transcript(cues: list[Cue], clip: ClipManifestEntry) -> str:
    return "\n".join(
        f"[{format_clock(cue.start)}-{format_clock(cue.end)}][{cue.source}] {cue.text}"
        for cue in cues
        if cue.start < clip.end_time and cue.end > clip.start_time
    )


class EgoGPTStyleClipCaptionBuilder:
    """Qwen3-VL adapter for EgoGPT's 30-second continuous-captioning role."""

    def __init__(
        self,
        timeline: VideoTimeline,
        cues: list[Cue],
        client: VisionLanguageClient,
        cache_dir: str | Path,
    ):
        self.timeline = timeline
        self.cues = cues
        self.client = client
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _cache_path(self, clip: ClipManifestEntry, transcript: str) -> Path:
        value = json.dumps(
            {
                "clip_id": clip.clip_id,
                "start": clip.start_time,
                "end": clip.end_time,
                "frames": clip.representative_frame_timestamps,
                "model": self.client.model,
                "provider": self.client.provider,
                "prompt": CLIP_PROMPT_VERSION,
                "image_max_side": self.client.image_max_side,
                "transcript_sha256": hashlib.sha256(
                    transcript.encode("utf-8")
                ).hexdigest(),
            },
            sort_keys=True,
        )
        digest = hashlib.sha256(value.encode("utf-8")).hexdigest()[:20]
        return self.cache_dir / f"{clip.clip_id}_{digest}.json"

    def build(self, clip: ClipManifestEntry, retry_errors: bool = True) -> dict[str, Any]:
        transcript = _aligned_transcript(self.cues, clip)
        cache_path = self._cache_path(clip, transcript)
        if cache_path.exists():
            value = json.loads(cache_path.read_text(encoding="utf-8"))
            if value.get("status") == "ok" or not retry_errors:
                value["cache_hit"] = True
                return value
        frames = [
            (
                str(frame["frame_id"]),
                format_clock(float(frame["timestamp"])),
                self.timeline.read_frame(float(frame["timestamp"])),
            )
            for frame in clip.representative_frames
        ]
        try:
            result = self.client.caption_clip(frames, transcript)
            caption = str(result.data.get("caption") or "")
            status = "ok" if caption else "error"
            error = None if caption else "empty caption"
            value = {
                "clip_id": clip.clip_id,
                "status": status,
                "error": error,
                "caption": caption,
                "segments": result.data.get("segments", []),
                "objects": result.data.get("objects", []),
                "events": result.data.get("events", []),
                "state_changes": result.data.get("state_changes", []),
                "uncertainties": result.data.get("uncertainties", []),
                "model": result.model,
                "prompt_version": CLIP_PROMPT_VERSION,
                "latency_ms": result.latency_ms,
                "input_tokens": result.input_tokens,
                "output_tokens": result.output_tokens,
                "raw_response": result.raw_text,
                "cache_hit": False,
            }
        except Exception as error:
            value = {
                "clip_id": clip.clip_id,
                "status": "error",
                "error": f"{type(error).__name__}: {error}",
                "caption": "",
                "segments": [],
                "objects": [],
                "events": [],
                "state_changes": [],
                "uncertainties": [],
                "model": self.client.model,
                "prompt_version": CLIP_PROMPT_VERSION,
                "latency_ms": None,
                "input_tokens": None,
                "output_tokens": None,
                "raw_response": "",
                "cache_hit": False,
            }
        cache_path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
        return value


def overlay_qwen_captions(
    clips: list[ClipMemory], caption_results: list[dict[str, Any]]
) -> list[ClipMemory]:
    by_id = {
        item["clip_id"]: item
        for item in caption_results
        if item.get("status") == "ok" and item.get("caption")
    }
    output = []
    for clip in clips:
        result = by_id.get(clip.clip_id)
        if result is None:
            output.append(clip)
            continue
        ingestion = dict(clip.ingestion)
        ingestion.update(
            {
                "clip_caption_model": result.get("model"),
                "clip_caption_prompt": result.get("prompt_version"),
                "clip_caption_latency_ms": result.get("latency_ms"),
                "clip_caption_input_tokens": result.get("input_tokens"),
                "clip_caption_output_tokens": result.get("output_tokens"),
            }
        )
        structured = {
            "segments": list(result.get("segments") or []),
            "objects": list(result.get("objects") or []),
            "events": list(result.get("events") or []),
            "state_changes": list(result.get("state_changes") or []),
        }
        object_ids = [
            _normalized_id(item.get("label") or item.get("object_id"))
            for item in structured["objects"]
            if isinstance(item, dict)
            and _normalized_id(item.get("label") or item.get("object_id"))
        ]
        event_ids = [
            _normalized_id(
                " ".join(
                    str(value or "")
                    for value in (item.get("action"), item.get("object"))
                )
            )
            for item in structured["events"]
            if isinstance(item, dict)
            and _normalized_id(
                " ".join(
                    str(value or "")
                    for value in (item.get("action"), item.get("object"))
                )
            )
        ]
        output.append(
            replace(
                clip,
                visual_caption=str(result["caption"]),
                structured_memory=json.dumps(structured, ensure_ascii=False),
                source_observation_ids=[
                    f"{clip.clip_id}:{item.get('segment_id', index)}"
                    for index, item in enumerate(structured["segments"])
                    if isinstance(item, dict)
                ],
                object_ids=list(dict.fromkeys(object_ids)),
                event_ids=list(dict.fromkeys(event_ids)),
                state_changes=structured["state_changes"],
                caption_source="qwen3_vl_8b_egogpt_style_30s",
                ingestion=ingestion,
            )
        )
    return output

