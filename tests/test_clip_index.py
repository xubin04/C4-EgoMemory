from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from egomemory.clip_index import build_clip_manifest
from egomemory.video_reader import VideoClip


class FakeTimeline:
    def __init__(self):
        self.clips = [
            VideoClip(Path("a.mp4"), 100.0, 30.0, 20.0, 600, 10, 10),
            VideoClip(Path("b.mp4"), 140.0, 17.0, 20.0, 340, 10, 10),
        ]


def test_clip_manifest_preserves_source_boundaries_and_gap():
    rows = build_clip_manifest(FakeTimeline(), "v_DAY1", "DAY1")
    assert [(row.start_time, row.end_time) for row in rows] == [
        (100.0, 130.0),
        (140.0, 157.0),
    ]
    assert rows[0].video_path.endswith("a.mp4")
    assert rows[1].video_path.endswith("b.mp4")
    assert all(row.end_time <= 130 or row.start_time >= 140 for row in rows)


def test_long_source_is_split_without_crossing_source():
    timeline = FakeTimeline()
    timeline.clips = [VideoClip(Path("long.mp4"), 0.0, 65.0, 20.0, 1300, 10, 10)]
    rows = build_clip_manifest(timeline, "v", "DAY1")
    assert [(row.start_time, row.end_time) for row in rows] == [
        (0.0, 30.0),
        (30.0, 60.0),
        (60.0, 65.0),
    ]

