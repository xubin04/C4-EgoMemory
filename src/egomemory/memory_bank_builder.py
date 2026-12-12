from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
from typing import Any, Iterable

from .clip_index import ClipManifestEntry
from .memory_bank import ClipMemory, TemporalSummary, write_jsonl
from .memory_text import structured_memory_text
from .srt_memory import Cue
from .time_utils import format_clock


def _overlaps(start: float, end: float, other_start: float, other_end: float) -> bool:
    return other_start < end and other_end > start


def _cue_text(cues: list[Cue]) -> str:
    return "\n".join(
        f"[{format_clock(cue.start)}-{format_clock(cue.end)}][{cue.source}] {cue.text}"
        for cue in cues
    )


def _collect_ids(records: list[dict[str, Any]], field: str) -> list[str]:
    values: set[str] = set()
    for record in records:
        observation = record.get("observation", {})
        for item in observation.get(field, []):
            key = "object_id" if field == "objects" else "event_id"
            if item.get(key):
                values.add(str(item[key]))
    return sorted(values)


def _state_changes(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    history: dict[str, tuple[str, str]] = {}
    changes: list[dict[str, Any]] = []
    for record in sorted(records, key=lambda item: item["start_time"]):
        for item in record.get("observation", {}).get("objects", []):
            object_id = str(item.get("object_id") or item.get("local_object_id") or "")
            if not object_id:
                continue
            location = str(item.get("location") or "")
            state = str(item.get("state") or "")
            previous = history.get(object_id)
            current = (location, state)
            if previous is not None and current != previous and any(current):
                changes.append(
                    {
                        "object_id": object_id,
                        "from_location": previous[0],
                        "to_location": location,
                        "from_state": previous[1],
                        "to_state": state,
                        "timestamp": record["start_time"],
                    }
                )
            history[object_id] = current
    return changes


def build_clip_memory_records(
    manifest: Iterable[ClipManifestEntry],
    cues: list[Cue],
    structured_records: list[dict[str, Any]] | None = None,
    *,
    cues_by_video: dict[str, list[Cue]] | None = None,
) -> list[ClipMemory]:
    """Adapt existing B observations and original captions to 30-second memory records.

    When a clip has no Qwen-generated structured observation, the action narration is
    kept as a clearly labelled dataset proxy. It is never presented as an EgoGPT output.
    """
    structured_records = structured_records or []
    output: list[ClipMemory] = []
    for entry in manifest:
        candidate_cues = (
            cues_by_video.get(entry.video_id, []) if cues_by_video is not None else cues
        )
        clip_cues = [
            cue
            for cue in candidate_cues
            if _overlaps(entry.start_time, entry.end_time, cue.start, cue.end)
        ]
        clip_records = [
            record
            for record in structured_records
            if record.get("status", "ok") == "ok"
            and record.get("video_id") == entry.video_id
            and _overlaps(
                entry.start_time,
                entry.end_time,
                float(record["start_time"]),
                float(record["end_time"]),
            )
        ]
        structured_parts = [structured_memory_text(record) for record in clip_records]
        structured = "\n".join(part for part in structured_parts if part.strip())
        narration = " ".join(
            cue.text for cue in clip_cues if cue.source == "transcript" and cue.text.strip()
        )
        visual_caption = structured or narration
        caption_source = (
            "qwen3_vl_structured_observations"
            if structured
            else "dataset_action_narration_proxy"
        )
        frames = [
            {
                "frame_id": str(frame["frame_id"]),
                "timestamp": float(frame["timestamp"]),
                "video_path": entry.video_path,
            }
            for frame in entry.representative_frames
        ]
        output.append(
            ClipMemory(
                clip_id=entry.clip_id,
                video_id=entry.video_id,
                date=entry.date,
                hour=entry.hour,
                start_time=entry.start_time,
                end_time=entry.end_time,
                video_path=entry.video_path,
                representative_frame_timestamps=entry.representative_frame_timestamps,
                evidence_frames=frames,
                visual_caption=visual_caption,
                transcript=_cue_text(clip_cues),
                structured_memory=structured,
                source_observation_ids=[
                    str(record["observation_id"]) for record in clip_records
                ],
                object_ids=_collect_ids(clip_records, "objects"),
                event_ids=_collect_ids(clip_records, "actions"),
                state_changes=_state_changes(clip_records),
                caption_source=caption_source,
                ingestion={
                    "structured_observation_count": len(clip_records),
                    "original_cue_count": len(clip_cues),
                },
            )
        )
    return output


def _compress_text(clips: list[ClipMemory], limit: int) -> str:
    blocks = []
    for clip in clips:
        text = clip.retrieval_text.strip()
        if not text:
            continue
        blocks.append(
            f"[{format_clock(clip.start_time)}-{format_clock(clip.end_time)}] {text}"
        )
    return "\n".join(blocks)[:limit]


def build_extractively_summarized_hierarchy(
    clips: list[ClipMemory],
) -> tuple[list[TemporalSummary], list[TemporalSummary]]:
    """Create reproducible bootstrap summaries without pretending they are LLM summaries.

    Production B output can replace these JSONL files with Qwen-generated summaries;
    the retrieval interface is identical.
    """
    by_hour: dict[tuple[str, str, int], list[ClipMemory]] = defaultdict(list)
    for clip in clips:
        by_hour[(clip.video_id, clip.date, clip.hour)].append(clip)
    hours: list[TemporalSummary] = []
    for (video_id, date, hour), members in sorted(by_hour.items()):
        members.sort(key=lambda item: item.start_time)
        hours.append(
            TemporalSummary(
                summary_id=f"{video_id}_{date}_h{hour:02d}",
                level="hour",
                video_id=video_id,
                date=date,
                hour=hour,
                start_time=members[0].start_time,
                end_time=members[-1].end_time,
                summary=_compress_text(members, 12000),
                child_ids=[item.clip_id for item in members],
                raw={"summary_method": "extractive_bootstrap"},
            )
        )
    by_day: dict[tuple[str, str], list[TemporalSummary]] = defaultdict(list)
    for item in hours:
        by_day[(item.video_id, item.date)].append(item)
    days: list[TemporalSummary] = []
    for (video_id, date), members in sorted(by_day.items()):
        members.sort(key=lambda item: item.start_time)
        days.append(
            TemporalSummary(
                summary_id=f"{video_id}_{date}_day",
                level="day",
                video_id=video_id,
                date=date,
                hour=None,
                start_time=members[0].start_time,
                end_time=members[-1].end_time,
                summary="\n".join(item.summary for item in members)[:24000],
                child_ids=[item.summary_id for item in members],
                raw={"summary_method": "extractive_bootstrap"},
            )
        )
    return hours, days


def load_structured_records(path: str | Path | None) -> list[dict[str, Any]]:
    if path is None:
        return []
    path = Path(path)
    if not path.exists():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def write_memory_bank(
    output_dir: str | Path,
    clips: list[ClipMemory],
    hours: list[TemporalSummary],
    days: list[TemporalSummary],
) -> None:
    output_dir = Path(output_dir)
    write_jsonl(output_dir / "clip_memory.jsonl", (item.to_dict() for item in clips))
    write_jsonl(output_dir / "hour_summaries.jsonl", (item.to_dict() for item in hours))
    write_jsonl(output_dir / "day_summaries.jsonl", (item.to_dict() for item in days))

