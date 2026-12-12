from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Iterable

import cv2
import numpy as np

from .time_utils import parse_clock


_VIDEO_CLOCK_RE = re.compile(r"_(\d{8})\.mp4$", re.IGNORECASE)


@dataclass(frozen=True)
class VideoClip:
    path: Path
    start: float
    duration: float
    fps: float
    frame_count: int
    width: int
    height: int

    @property
    def end(self) -> float:
        return self.start + self.duration


class VideoTimeline:
    """Chronological access to EgoLife's timestamp-named video chunks."""

    def __init__(self, root: str | Path):
        root = Path(root)
        paths = sorted(root.glob("*.mp4"), key=self._clock_from_path)
        if not paths:
            raise FileNotFoundError(f"No .mp4 clips found under {root}")
        self.root = root
        self.clips = [self._probe(path) for path in paths]

    @classmethod
    def from_video(cls, path: str | Path, start: float = 0.0) -> "VideoTimeline":
        """Create a relative timeline for one arbitrarily named source video.

        EgoLife uses absolute-clock filenames, while GroundVQA/Ego4D short clips use
        names such as ``dev_1.mp4`` and timestamps relative to the source video.  This
        constructor keeps the legacy absolute-clock path untouched.
        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(path)
        timeline = cls.__new__(cls)
        timeline.root = path.parent
        timeline.clips = [timeline._probe_path(path, float(start))]
        return timeline

    @staticmethod
    def _clock_from_path(path: Path) -> float:
        match = _VIDEO_CLOCK_RE.search(path.name)
        if not match:
            raise ValueError(f"Video filename has no HHMMSScc suffix: {path.name}")
        return parse_clock(match.group(1))

    def _probe(self, path: Path) -> VideoClip:
        return self._probe_path(path, self._clock_from_path(path))

    @staticmethod
    def _probe_path(path: Path, start: float) -> VideoClip:
        capture = cv2.VideoCapture(str(path))
        if not capture.isOpened():
            raise OSError(f"Could not open video: {path}")
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        capture.release()
        if fps <= 0 or frame_count <= 0:
            raise ValueError(f"Invalid video metadata: {path}")
        return VideoClip(
            path=path,
            start=start,
            duration=frame_count / fps,
            fps=fps,
            frame_count=frame_count,
            width=width,
            height=height,
        )

    @property
    def start(self) -> float:
        return self.clips[0].start

    @property
    def end(self) -> float:
        return max(clip.end for clip in self.clips)

    def locate(self, timestamp: float) -> tuple[VideoClip, float]:
        for clip in self.clips:
            if clip.start <= timestamp < clip.end:
                return clip, timestamp - clip.start
        # A question issued at the end of a relative GroundVQA clip legitimately
        # uses ``query_time == duration``.  Map that boundary to the last decodable
        # frame without changing the public query cutoff.
        if abs(timestamp - self.end) <= 1e-6:
            clip = max(self.clips, key=lambda item: item.end)
            return clip, max(0.0, clip.duration - 1.0 / clip.fps)
        raise IndexError(f"Timestamp {timestamp:.2f} is outside the available clips")

    def read_frame(self, timestamp: float) -> np.ndarray:
        """Read one BGR frame at an absolute clock timestamp."""
        clip, offset = self.locate(timestamp)
        capture = cv2.VideoCapture(str(clip.path))
        capture.set(cv2.CAP_PROP_POS_MSEC, max(0.0, offset) * 1000)
        ok, frame = capture.read()
        capture.release()
        if not ok or frame is None:
            raise OSError(f"Could not decode {clip.path.name} at +{offset:.2f}s")
        return frame

    def save_frame(self, timestamp: float, output_path: str | Path) -> Path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(output_path), self.read_frame(timestamp)):
            raise OSError(f"Could not write frame: {output_path}")
        return output_path

    def sample_uniform(self, query_time: float, count: int) -> list[float]:
        """Return at most ``count`` timestamps, never later than ``query_time``."""
        if count < 1:
            raise ValueError("count must be positive")
        upper = min(query_time, self.end)
        if upper < self.start:
            return []
        if count == 1 or upper == self.start:
            return [upper]
        return np.linspace(self.start, upper, count).tolist()

    def frame_manifest(self, interval_seconds: float = 2.0) -> Iterable[float]:
        """Yield lazy absolute timestamps instead of eagerly decoding every frame."""
        if interval_seconds <= 0:
            raise ValueError("interval_seconds must be positive")
        timestamp = self.start
        while timestamp <= self.end:
            try:
                self.locate(timestamp)
            except IndexError:
                timestamp += interval_seconds
                continue
            yield timestamp
            timestamp += interval_seconds

