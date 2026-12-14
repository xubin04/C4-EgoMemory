"""Tests for VideoTimeline, ClipManifest, SRT parsing, association, and HierarchicalMemoryBank."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from egomemory.memory import (
    ClipMemory,
    Cue,
    HierarchicalMemoryBank,
    TemporalSummary,
    aligned_cues,
    associate_records,
    build_clip_memory_records,
    build_extractively_summarized_hierarchy,
    build_observations,
    canonical_label,
    group_contiguous_records,
    is_complete_before,
    load_structured_records,
    parse_relative_srt,
    parse_srt,
    raw_caption_text,
    readable_evidence,
    structured_memory_text,
    windows_for_timeline,
    write_memory_bank,
)
from egomemory.video import (
    VideoClip,
    VideoTimeline,
    build_clip_manifest,
    format_clock,
    load_clip_manifest,
    parse_clock,
    representative_timestamps,
    write_clip_manifest,
)


def _make_dummy_mp4(path: Path, frames: int = 20, fps: float = 2.0) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (64, 64))
    assert writer.isOpened()
    for i in range(frames):
        frame = np.full((64, 64, 3), fill_value=(i * 10) % 255, dtype=np.uint8)
        writer.write(frame)
    writer.release()
    return path


def test_clock_and_timeline_clip_manifest(tmp_path: Path) -> None:
    assert parse_clock("01:02:03") == 3723.0
    assert parse_clock("05:10") == 310.0
    assert format_clock(3723) == "01:02:03"

    vid1 = _make_dummy_mp4(tmp_path / "01.mp4", frames=20, fps=2.0)  # 10s
    vid2 = _make_dummy_mp4(tmp_path / "02.mp4", frames=30, fps=2.0)  # 15s
    timeline = VideoTimeline(tmp_path)
    assert timeline.duration == pytest.approx(25.0, abs=0.1)

    clip, offset = timeline.locate(timeline.end)
    assert clip.path == vid2
    assert offset >= 0.0
    frame = timeline.read_frame(12.0)
    assert frame.shape == (64, 64, 3)

    manifest = build_clip_manifest(timeline, "VID1", "DAY1", clip_duration=30.0, representative_frame_count=3)
    assert len(manifest) == 2  # Never crosses source clip boundary between vid1 and vid2
    assert manifest[0].end_time == pytest.approx(10.0, abs=0.1)
    assert manifest[1].start_time == pytest.approx(10.0, abs=0.1)
    assert len(manifest[0].representative_timestamps) == 3
    assert all(manifest[0].start_time <= t < manifest[0].end_time for t in manifest[0].representative_timestamps)

    out_path = tmp_path / "manifest.jsonl"
    write_clip_manifest(out_path, manifest)
    loaded = load_clip_manifest(out_path)
    assert len(loaded) == 2
    assert loaded[0].clip_id == manifest[0].clip_id


def test_representative_timestamps_bounds() -> None:
    pts = representative_timestamps(30.0, 60.0, count=30)
    assert len(pts) == 30
    assert all(30.0 <= p < 60.0 for p in pts)


def test_srt_association_and_memory_text(tmp_path: Path) -> None:
    srt_path = tmp_path / "sample.srt"
    srt_path.write_text(
        "1\n00:00:01,000 --> 00:00:04,000\nPick up the mug.\n\n"
        "2\n00:00:07,000 --> 00:00:09,000\nOpen the fridge.\n",
        encoding="utf-8",
    )
    cues = parse_relative_srt(srt_path)
    assert len(cues) == 2
    assert len(aligned_cues(cues, 0.0, 5.0)) == 1
    obs = build_observations(cues, window_seconds=6.0)
    assert len(obs) == 2

    assert canonical_label("Fridge") == "refrigerator"
    assert canonical_label("Mug") == "cup"
    linked = associate_records(
        [
            {"start_time": 0, "end_time": 6, "entities": ["Mug", "Fridge"], "events": ["pick up"]},
            {"start_time": 6, "end_time": 12, "entities": ["cup"], "events": ["open"]},
        ]
    )
    assert linked[0]["object_ids"][0] == linked[1]["object_ids"][0]
    assert len(group_contiguous_records(linked, gap_tolerance=1.0)) == 1

    rec = {
        "visual_caption": "Looking at counter",
        "structured_memory": ["Picked cup"],
        "entities": ["cup"],
        "events": ["pick up"],
        "state_changes": ["cup in hand"],
    }
    assert "Looking at counter" in raw_caption_text(rec)
    assert "Entities: cup" in structured_memory_text(rec)
    assert "Looking at counter" in readable_evidence(rec)


def test_hierarchical_memory_bank_and_causality(tmp_path: Path) -> None:
    assert is_complete_before("DAY1", 60.0, "DAY1", 60.0)
    assert not is_complete_before("DAY1", 61.0, "DAY1", 60.0)
    assert is_complete_before("DAY1", 500.0, "DAY2", 10.0)

    c1 = ClipMemory(clip_id="c1", video_id="V1", date="DAY1", source_path="v.mp4", start_time=0.0, end_time=30.0, visual_caption="boil water")
    c2 = ClipMemory(clip_id="c2", video_id="V1", date="DAY1", source_path="v.mp4", start_time=30.0, end_time=60.0, visual_caption="pour coffee")
    c3 = ClipMemory(clip_id="c3", video_id="V1", date="DAY1", source_path="v.mp4", start_time=60.0, end_time=90.0, visual_caption="wash cup")
    hours, days = build_extractively_summarized_hierarchy([c1, c2, c3])
    write_memory_bank(tmp_path, [c1, c2, c3], hours, days)

    bank = HierarchicalMemoryBank.from_directory(tmp_path)
    eligible = bank.eligible_clips("V1", "DAY1", 60.0)
    assert [c.clip_id for c in eligible] == ["c1", "c2"]
    assert bank.eligible_hours("V1", "DAY1", 60.0) == []  # summary end_time=90 > 60
    assert len(bank.eligible_days("V1", "DAY1", 90.0)) == 1
