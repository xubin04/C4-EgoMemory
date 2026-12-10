from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from typing import Iterable

from .video_reader import VideoTimeline


@dataclass(frozen=True)
class ClipManifestEntry:
    """One native retrieval clip that never crosses a source-video boundary."""

    clip_id: str
    video_id: str
    date: str
    hour: int
    start_time: float
    end_time: float
    video_path: str
    representative_frame_timestamps: list[float]
    representative_frames: list[dict[str, float | str]]

    @property
    def duration(self) -> float:
        return self.end_time - self.start_time

    def to_dict(self) -> dict:
        return asdict(self)


def representative_timestamps(start: float, end: float, count: int = 3) -> list[float]:
    if count < 1:
        raise ValueError("count must be positive")
    if end <= start:
        raise ValueError("clip end must be later than clip start")
    margin = min(0.08, (end - start) / 20)
    first = start + margin
    last = end - margin
    if count == 1:
        return [(first + last) / 2]
    step = (last - first) / (count - 1)
    return [first + index * step for index in range(count)]


def build_clip_manifest(
    timeline: VideoTimeline,
    video_id: str,
    date: str,
    target_seconds: float = 30.0,
    representative_frame_count: int = 3,
) -> list[ClipManifestEntry]:
    """Build native 30-second units without crossing source MP4s or filling gaps."""
    if target_seconds <= 0:
        raise ValueError("target_seconds must be positive")
    entries: list[ClipManifestEntry] = []
    clip_index = 0
    for source in timeline.clips:
        part_count = max(1, math.ceil(source.duration / target_seconds))
        for part in range(part_count):
            start = source.start + part * target_seconds
            end = min(source.end, start + target_seconds)
            if end - start < 0.05:
                continue
            timestamps = representative_timestamps(
                start, end, count=representative_frame_count
            )
            clip_id = f"{video_id}_c{clip_index:04d}"
            entries.append(
                ClipManifestEntry(
                    clip_id=clip_id,
                    video_id=video_id,
                    date=date,
                    hour=int(start // 3600),
                    start_time=start,
                    end_time=end,
                    video_path=str(source.path.resolve()),
                    representative_frame_timestamps=timestamps,
                    representative_frames=[
                        {"frame_id": f"f{index}", "timestamp": timestamp}
                        for index, timestamp in enumerate(timestamps)
                    ],
                )
            )
            clip_index += 1
    return entries


def write_clip_manifest(path: str | Path, entries: Iterable[ClipManifestEntry]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for entry in entries:
            handle.write(json.dumps(entry.to_dict(), ensure_ascii=False) + "\n")
    return path


def load_clip_manifest(path: str | Path) -> list[ClipManifestEntry]:
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        value = json.loads(line)
        frames = value.get("representative_frames") or [
            {"frame_id": f"f{index}", "timestamp": timestamp}
            for index, timestamp in enumerate(value["representative_frame_timestamps"])
        ]
        value["representative_frames"] = frames
        rows.append(ClipManifestEntry(**value))
    return rows

