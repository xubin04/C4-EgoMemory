from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import re
from typing import Any, Iterable


_DAY_RE = re.compile(r"DAY(\d+)", re.IGNORECASE)


def day_number(date: str) -> int:
    match = _DAY_RE.search(str(date))
    if not match:
        raise ValueError(f"Invalid EgoLife date: {date!r}")
    return int(match.group(1))


def is_complete_before(
    date: str, end_time: float, query_date: str, query_time: float
) -> bool:
    item_day = day_number(date)
    query_day = day_number(query_date)
    return item_day < query_day or (item_day == query_day and end_time <= query_time + 1e-6)


def _text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        return " ".join(_text(item) for item in value.values())
    if isinstance(value, list):
        return " ".join(_text(item) for item in value)
    return str(value)


def _string_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(item) for item in value if item is not None and str(item)]
    return [str(value)] if str(value) else []


@dataclass(frozen=True)
class ClipMemory:
    clip_id: str
    video_id: str
    date: str
    hour: int
    start_time: float
    end_time: float
    video_path: str
    representative_frame_timestamps: list[float]
    evidence_frames: list[dict[str, Any]]
    visual_caption: str
    transcript: str
    structured_memory: str = ""
    source_observation_ids: list[str] = field(default_factory=list)
    object_ids: list[str] = field(default_factory=list)
    event_ids: list[str] = field(default_factory=list)
    state_changes: list[dict[str, Any]] = field(default_factory=list)
    caption_source: str = "unknown"
    ingestion: dict[str, Any] = field(default_factory=dict)
    raw: dict[str, Any] = field(default_factory=dict, compare=False, repr=False)

    @property
    def retrieval_text(self) -> str:
        # Original transcript is intentionally retained alongside visual memory.
        return "\n".join(
            value
            for value in (self.visual_caption, self.transcript, self.structured_memory)
            if value.strip()
        )

    def to_dict(self) -> dict[str, Any]:
        result = dict(self.raw)
        result.update(
            {
                "clip_id": self.clip_id,
                "video_id": self.video_id,
                "date": self.date,
                "hour": self.hour,
                "start_time": self.start_time,
                "end_time": self.end_time,
                "video_path": self.video_path,
                "representative_frame_timestamps": self.representative_frame_timestamps,
                "evidence_frames": self.evidence_frames,
                "visual_caption": self.visual_caption,
                "transcript": self.transcript,
                "structured_memory": self.structured_memory,
                "source_observation_ids": self.source_observation_ids,
                "object_ids": self.object_ids,
                "event_ids": self.event_ids,
                "state_changes": self.state_changes,
                "caption_source": self.caption_source,
                "ingestion": self.ingestion,
            }
        )
        return result

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "ClipMemory":
        required = (
            "clip_id",
            "video_id",
            "date",
            "start_time",
            "end_time",
            "video_path",
        )
        missing = [key for key in required if key not in value]
        if missing:
            raise ValueError(f"clip memory is missing required fields: {missing}")
        start = float(value["start_time"])
        end = float(value["end_time"])
        if end <= start:
            raise ValueError(f"invalid clip range for {value['clip_id']}: {start}--{end}")
        timestamps = [
            float(item) for item in value.get("representative_frame_timestamps", [])
        ]
        frames = list(value.get("evidence_frames") or value.get("representative_frames") or [])
        if not frames:
            frames = [
                {"frame_id": f"f{index}", "timestamp": timestamp}
                for index, timestamp in enumerate(timestamps)
            ]
        visual_caption = _text(
            value.get("visual_caption")
            or value.get("caption")
            or value.get("description")
            or value.get("text")
        )
        transcript = _text(
            value.get("transcript")
            or value.get("original_transcript")
            or value.get("transcripts")
        )
        return cls(
            clip_id=str(value["clip_id"]),
            video_id=str(value["video_id"]),
            date=str(value["date"]),
            hour=int(value.get("hour", start // 3600)),
            start_time=start,
            end_time=end,
            video_path=str(value["video_path"]),
            representative_frame_timestamps=timestamps,
            evidence_frames=frames,
            visual_caption=visual_caption,
            transcript=transcript,
            structured_memory=_text(value.get("structured_memory")),
            source_observation_ids=_string_list(value.get("source_observation_ids")),
            object_ids=_string_list(value.get("object_ids")),
            event_ids=_string_list(value.get("event_ids")),
            state_changes=list(value.get("state_changes") or []),
            caption_source=str(value.get("caption_source") or "unknown"),
            ingestion=dict(value.get("ingestion") or {}),
            raw=dict(value),
        )


@dataclass(frozen=True)
class TemporalSummary:
    summary_id: str
    level: str
    video_id: str
    date: str
    start_time: float
    end_time: float
    summary: str
    hour: int | None = None
    child_ids: list[str] = field(default_factory=list)
    keywords: list[str] = field(default_factory=list)
    raw: dict[str, Any] = field(default_factory=dict, compare=False, repr=False)

    @property
    def retrieval_text(self) -> str:
        return " ".join([self.summary, *self.keywords]).strip()

    def to_dict(self) -> dict[str, Any]:
        result = dict(self.raw)
        result.update(
            {
                "summary_id": self.summary_id,
                "level": self.level,
                "video_id": self.video_id,
                "date": self.date,
                "hour": self.hour,
                "start_time": self.start_time,
                "end_time": self.end_time,
                "summary": self.summary,
                "child_ids": self.child_ids,
                "keywords": self.keywords,
            }
        )
        return result

    @classmethod
    def from_dict(cls, value: dict[str, Any], level: str) -> "TemporalSummary":
        start = float(value["start_time"])
        end = float(value["end_time"])
        summary_id = str(
            value.get("summary_id")
            or value.get(f"{level}_id")
            or f"{value['video_id']}_{value['date']}_{level}_{int(start)}"
        )
        child_ids = value.get("child_ids")
        if child_ids is None:
            child_ids = value.get("child_clip_ids" if level == "hour" else "child_hour_ids")
        return cls(
            summary_id=summary_id,
            level=level,
            video_id=str(value["video_id"]),
            date=str(value["date"]),
            hour=(int(value["hour"]) if value.get("hour") is not None else None),
            start_time=start,
            end_time=end,
            summary=_text(value.get("summary") or value.get("generated_text")),
            child_ids=_string_list(child_ids),
            keywords=_string_list(value.get("keywords")),
            raw=dict(value),
        )


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def write_jsonl(path: str | Path, rows: Iterable[dict[str, Any]]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return path


class HierarchicalMemoryBank:
    def __init__(
        self,
        clips: list[ClipMemory],
        hour_summaries: list[TemporalSummary],
        day_summaries: list[TemporalSummary],
    ):
        self.clips = sorted(clips, key=lambda item: (day_number(item.date), item.start_time))
        self.hour_summaries = sorted(
            hour_summaries, key=lambda item: (day_number(item.date), item.start_time)
        )
        self.day_summaries = sorted(
            day_summaries, key=lambda item: (day_number(item.date), item.start_time)
        )
        self.clips_by_id = {item.clip_id: item for item in self.clips}

    @classmethod
    def from_directory(cls, directory: str | Path) -> "HierarchicalMemoryBank":
        directory = Path(directory)
        clips = [
            ClipMemory.from_dict(row) for row in read_jsonl(directory / "clip_memory.jsonl")
        ]
        hours = [
            TemporalSummary.from_dict(row, "hour")
            for row in read_jsonl(directory / "hour_summaries.jsonl")
        ]
        days = [
            TemporalSummary.from_dict(row, "day")
            for row in read_jsonl(directory / "day_summaries.jsonl")
        ]
        return cls(clips, hours, days)

    def infer_query_date(self, video_id: str) -> str:
        match = _DAY_RE.search(video_id)
        if match:
            return f"DAY{int(match.group(1))}"
        dates = sorted({clip.date for clip in self.clips if clip.video_id == video_id}, key=day_number)
        if len(dates) != 1:
            raise ValueError("query_date is required when video_id spans zero or multiple dates")
        return dates[0]

    def eligible_clips(
        self, video_id: str, query_date: str, query_time: float
    ) -> list[ClipMemory]:
        return [
            item
            for item in self.clips
            if item.video_id == video_id
            and is_complete_before(item.date, item.end_time, query_date, query_time)
        ]

