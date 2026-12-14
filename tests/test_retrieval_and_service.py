"""Tests for BM25, HierarchicalEgoRAG, ACService, and AC Focus visual readout strategies."""

from __future__ import annotations

from dataclasses import dataclass

import pytest

from egomemory.memory import ClipMemory, HierarchicalMemoryBank, TemporalSummary
from egomemory.retrieval import BM25Retriever, HierarchicalEgoRAG
from egomemory.service import ACService
from egomemory.strategies import fits_three_clips, select_m0, select_m1, select_m2_egorag, visual_readout
from egomemory.video import VideoClip, VideoTimeline


def _timeline(duration: float = 120.0) -> VideoTimeline:
    return VideoTimeline([VideoClip(path=__import__("pathlib").Path("dummy.mp4"), start=0.0, end=duration, fps=2.0, frame_count=int(duration * 2))])


def test_bm25_and_hierarchical_egorag_causality() -> None:
    clips = [
        ClipMemory(clip_id="c1", video_id="V1", date="DAY1", source_path="a.mp4", start_time=0.0, end_time=30.0, visual_caption="picked up blue mug from desk", entities=["cup"]),
        ClipMemory(clip_id="c2", video_id="V1", date="DAY1", source_path="a.mp4", start_time=30.0, end_time=60.0, visual_caption="washed hands at sink", entities=["sink"]),
        ClipMemory(clip_id="c3", video_id="V1", date="DAY1", source_path="a.mp4", start_time=90.0, end_time=120.0, visual_caption="put blue mug on top shelf", entities=["cup"]),
    ]
    hours = [
        TemporalSummary(summary_id="h1", level="hour", video_id="V1", date="DAY1", start_time=0.0, end_time=60.0, summary="mug at desk and sink", clip_ids=["c1", "c2"]),
        TemporalSummary(summary_id="h2", level="hour", video_id="V1", date="DAY1", start_time=60.0, end_time=120.0, summary="mug on shelf", clip_ids=["c3"]),
    ]
    bank = HierarchicalMemoryBank(clips, hours, [])
    rag = HierarchicalEgoRAG(bank, top_clips=2)
    bundle = rag.retrieve("Where is the blue mug?", video_id="V1", query_date="DAY1", query_time=70.0)
    ids = [c.clip_id for c in bundle.clips]
    assert "c3" not in ids
    assert ids[0] == "c1"

    bm25 = BM25Retriever(["alpha beta", "gamma delta"])
    assert bm25.search("gamma", top_k=1)[0].index == 1


def test_ac_service_modes_and_focus_readouts() -> None:
    tl = _timeline(240.0)
    clips = [
        ClipMemory(clip_id="c1", video_id="V1", date="DAY1", source_path="a.mp4", start_time=0.0, end_time=30.0, visual_caption="opened drawer"),
        ClipMemory(clip_id="c2", video_id="V1", date="DAY1", source_path="a.mp4", start_time=30.0, end_time=60.0, visual_caption="picked up screwdriver"),
    ]
    bank = HierarchicalMemoryBank(clips, [], [])
    rag = HierarchicalEgoRAG(bank)
    svc = ACService("V1", tl, egorag=rag, m1_frames=16)

    m0 = svc.select_evidence(180.0, "Where is the screwdriver?", mode="M0")
    assert len(m0.point_timestamps) == 1 and m0.point_timestamps[0] == 180.0

    m1 = svc.select_evidence(180.0, "Where is the screwdriver?", mode="M1")
    assert len(m1.point_timestamps) == 16 and max(m1.point_timestamps) <= 180.0

    m2 = svc.select_evidence(180.0, "Where is the screwdriver?", mode="M2+")
    assert m2.strategy == "M2+" and all(t <= 180.0 for t in m2.point_timestamps)

    assert not fits_three_clips(tl, 120.0)
    assert fits_three_clips(_timeline(80.0), 80.0)

    sel_focus = visual_readout(tl, 180.0, "How many times did I open drawer?", [(0.0, 30.0)], focus=True)
    assert sel_focus.trace["tail_seconds"] == 60.0
    assert all(0.0 <= t <= 180.0 for t in sel_focus.point_timestamps)

    sel_dual = visual_readout(tl, 180.0, "Where did I put it?", [(0.0, 30.0)], focus=True, initial=[(30.0, 60.0)])
    assert sel_dual.strategy == "M2-Dual"
    assert len(sel_dual.interval_timestamps) == 2
