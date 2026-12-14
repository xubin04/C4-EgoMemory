"""Time helpers, source-boundary-preserving video reading, and 30s clip manifests."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import threading
from typing import Any, Sequence

import cv2
import numpy as np


def _floor_ms(value: float) -> float:
    return math.floor(float(value) * 1000.0 + 1e-9) / 1000.0


def parse_clock(value: str | int | float) -> float:
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip()
    if ":" not in text:
        return float(text)
    parts = text.split(":")
    if len(parts) == 2:
        minutes, seconds = parts
        return int(minutes) * 60.0 + float(seconds)
    if len(parts) == 3:
        hours, minutes, seconds = parts
        return int(hours) * 3600.0 + int(minutes) * 60.0 + float(seconds)
    raise ValueError(f"Invalid clock string: {value!r}")


def format_clock(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


@dataclass(frozen=True)
class VideoClip:
    path: Path
    start: float
    end: float
    fps: float
    frame_count: int
    width: int = 0
    height: int = 0

    @property
    def duration(self) -> float:
        return self.end - self.start


def _probe_video(path: Path) -> tuple[float, int, int, int]:
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise ValueError(f"Unable to open video: {path}")
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        if fps <= 0 or frame_count <= 0:
            raise ValueError(f"Invalid video metadata for {path}: fps={fps}, frames={frame_count}")
        return fps, frame_count, width, height
    finally:
        capture.release()


class VideoTimeline:
    """Contiguous timeline over one video file or a directory of MP4 segments."""

    def __init__(self, source: Path | str | Sequence[VideoClip]) -> None:
        if isinstance(source, (str, Path)):
            target = Path(source)
            paths = sorted(target.glob("*.mp4")) if target.is_dir() else [target]
            if not paths:
                raise FileNotFoundError(f"No MP4 clips found at {target}")
            clips: list[VideoClip] = []
            cursor = 0.0
            for path in paths:
                fps, frame_count, width, height = _probe_video(path)
                duration = frame_count / fps
                clips.append(
                    VideoClip(
                        path=path,
                        start=cursor,
                        end=cursor + duration,
                        fps=fps,
                        frame_count=frame_count,
                        width=width,
                        height=height,
                    )
                )
                cursor += duration
            self.clips = clips
        else:
            self.clips = list(source)
            if not self.clips:
                raise ValueError("VideoTimeline requires at least one VideoClip")

        self.start = self.clips[0].start
        self.end = self.clips[-1].end
        self._lock = threading.Lock()

    @classmethod
    def from_video(cls, path: Path | str) -> "VideoTimeline":
        return cls(Path(path))

    @property
    def duration(self) -> float:
        return self.end - self.start

    def locate(self, timestamp: float) -> tuple[VideoClip, float]:
        if timestamp < self.start - 1e-6 or timestamp > self.end + 1e-6:
            raise ValueError(f"Timestamp {timestamp} outside timeline [{self.start}, {self.end}]")
        if abs(timestamp - self.end) <= 1e-6:
            last = self.clips[-1]
            return last, max(0.0, last.duration - 1.0 / last.fps)
        for clip in self.clips:
            if clip.start - 1e-6 <= timestamp < clip.end - 1e-9:
                return clip, max(0.0, timestamp - clip.start)
        last = self.clips[-1]
        return last, max(0.0, min(last.duration, timestamp - last.start))

    def read_frame(self, timestamp: float) -> np.ndarray:
        clip, offset = self.locate(timestamp)
        frame_index = min(max(0, int(offset * clip.fps)), max(0, clip.frame_count - 1))
        with self._lock:
            capture = cv2.VideoCapture(str(clip.path))
            try:
                if not capture.isOpened():
                    raise ValueError(f"Unable to open video: {clip.path}")
                capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
                ok, frame = capture.read()
                if not ok or frame is None:
                    fallback_index = max(0, clip.frame_count - 1)
                    capture.set(cv2.CAP_PROP_POS_FRAMES, fallback_index)
                    ok, frame = capture.read()
                if not ok or frame is None:
                    raise ValueError(f"Failed to read frame {frame_index} from {clip.path}")
                return frame
            finally:
                capture.release()

    def save_frame(self, timestamp: float, output_path: Path) -> Path:
        frame = self.read_frame(timestamp)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(output_path), frame):
            raise OSError(f"Failed to write frame to {output_path}")
        return output_path

    def sample_uniform(self, start: float, end: float, count: int) -> list[float]:
        if count <= 0:
            return []
        lo = max(self.start, start)
        hi = min(self.end, end)
        if hi < lo:
            raise ValueError(f"Invalid sampling range [{start}, {end}]")
        if count == 1 or abs(hi - lo) <= 1e-9:
            return [_floor_ms(hi)]
        return [_floor_ms(lo + (hi - lo) * i / (count - 1)) for i in range(count)]

    def frame_manifest(self, timestamps: Sequence[float]) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for ts in timestamps:
            clip, offset = self.locate(ts)
            rows.append(
                {
                    "timestamp": float(ts),
                    "clock": format_clock(ts),
                    "source_path": str(clip.path),
                    "local_offset": round(offset, 4),
                    "frame_index": min(max(0, int(offset * clip.fps)), max(0, clip.frame_count - 1)),
                }
            )
        return rows


@dataclass(frozen=True)
class ClipManifestEntry:
    clip_id: str
    video_id: str
    date: str
    source_path: str
    start_time: float
    end_time: float
    duration: float
    fps: float
    frame_count: int
    representative_timestamps: list[float]
    representative_frame_ids: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "ClipManifestEntry":
        return cls(
            clip_id=str(payload["clip_id"]),
            video_id=str(payload["video_id"]),
            date=str(payload["date"]),
            source_path=str(payload["source_path"]),
            start_time=float(payload["start_time"]),
            end_time=float(payload["end_time"]),
            duration=float(payload["duration"]),
            fps=float(payload["fps"]),
            frame_count=int(payload["frame_count"]),
            representative_timestamps=[float(x) for x in payload.get("representative_timestamps", [])],
            representative_frame_ids=[str(x) for x in payload.get("representative_frame_ids", [])],
        )


def representative_timestamps(start_time: float, end_time: float, count: int = 3) -> list[float]:
    if count <= 0 or end_time <= start_time:
        return []
    duration = end_time - start_time
    return [round(start_time + duration * (i + 0.5) / count, 3) for i in range(count)]


def build_clip_manifest(
    timeline: VideoTimeline,
    video_id: str,
    date: str = "DAY1",
    clip_duration: float = 30.0,
    representative_frame_count: int = 3,
) -> list[ClipManifestEntry]:
    if clip_duration <= 0:
        raise ValueError("clip_duration must be positive")
    entries: list[ClipManifestEntry] = []
    index = 0
    for clip in timeline.clips:
        seg_start = clip.start
        while seg_start < clip.end - 1e-6:
            seg_end = min(clip.end, seg_start + clip_duration)
            index += 1
            clip_id = f"{video_id}_{date}_clip_{index:04d}"
            reps = representative_timestamps(seg_start, seg_end, representative_frame_count)
            rep_ids = [f"{clip_id}_f{i:02d}" for i in range(1, len(reps) + 1)]
            entries.append(
                ClipManifestEntry(
                    clip_id=clip_id,
                    video_id=video_id,
                    date=date,
                    source_path=str(clip.path),
                    start_time=round(seg_start, 3),
                    end_time=round(seg_end, 3),
                    duration=round(seg_end - seg_start, 3),
                    fps=clip.fps,
                    frame_count=max(1, round((seg_end - seg_start) * clip.fps)),
                    representative_timestamps=reps,
                    representative_frame_ids=rep_ids,
                )
            )
            seg_start = seg_end
    return entries


def write_clip_manifest(path: Path, entries: Sequence[ClipManifestEntry]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "\n".join(json.dumps(item.to_dict(), ensure_ascii=False) for item in entries)
    path.write_text(text + ("\n" if entries else ""), encoding="utf-8")


def load_clip_manifest(path: Path) -> list[ClipManifestEntry]:
    return [
        ClipManifestEntry.from_dict(json.loads(line))
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
