"""Tests for causal floor rounding, M2-causal, M3-Focus, listwise reranker, and C2+ span grounding."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from egomemory.clarify import select_candidate_span
from egomemory.datasets import expand_retrieval_query
from egomemory.memory import ClipMemory
from egomemory.retrieval import ClipListwiseReranker, EvidenceBundle, EvidenceClip
from egomemory.strategies import _floor_ms, select_m0, select_m1, select_m2_causal, select_m3_focus
from egomemory.video import VideoClip, VideoTimeline, _floor_ms as video_floor_ms


def _timeline(duration: float = 479.966667) -> VideoTimeline:
    return VideoTimeline(
        [VideoClip(path=Path("dummy.mp4"), start=0.0, end=duration, fps=30.0, frame_count=int(round(duration * 30)))]
    )


def _bundle(spans: list[tuple[float, float]], qt: float = 120.0) -> EvidenceBundle:
    clips = [
        EvidenceClip(
            clip_id=f"c{i}",
            video_id="v1",
            date="DAY1",
            start_time=s,
            end_time=e,
            score=1.0 / i,
            rank=i,
            text=f"clip {i}",
        )
        for i, (s, e) in enumerate(spans, 1)
    ]
    return EvidenceBundle(strategy="M2", video_id="v1", query_date="DAY1", query_time=qt, clips=clips)


def test_floor_ms_strict_causality() -> None:
    qt = 479.966667
    floored = _floor_ms(qt)
    assert floored == video_floor_ms(qt) == 479.966
    assert floored <= qt
    assert _floor_ms(30.0) == 30.0

    tl = _timeline(qt)
    m0 = select_m0(tl, qt)
    m1 = select_m1(tl, qt, num_frames=16)
    assert all(t <= qt for t in m0.point_timestamps)
    assert all(t <= qt for t in m1.point_timestamps)


def test_select_m2_causal_active_clip_and_fallback() -> None:
    tl = _timeline(200.0)

    # Empty bundle should fall back to uniform causal frames instead of collapsing to 1 frame.
    empty_sel = select_m2_causal(None, tl, query_time=24.5, fallback_frames=8)
    assert empty_sel.strategy == "M2-causal-fallback"
    assert len(empty_sel.point_timestamps) == 8
    assert max(empty_sel.point_timestamps) <= 24.5

    # Active clip [120.0, 142.3456] is sampled in addition to past retrieved clip [0.0, 30.0].
    bundle = _bundle([(0.0, 30.0), (150.0, 180.0)], qt=142.3456)
    sel = select_m2_causal(bundle, tl, query_time=142.3456, frames_per_clip=3, active_frames=5)
    assert sel.strategy == "M2-causal"
    assert any(120.0 <= t <= 142.3456 for t in sel.point_timestamps)
    assert all(t <= 142.3456 for t in sel.point_timestamps)
    assert not any(150.0 <= t <= 180.0 for t in sel.point_timestamps)


def test_select_m3_focus_budget_and_tail() -> None:
    tl = _timeline(300.0)

    short_sel = select_m3_focus(_bundle([(0.0, 30.0)], qt=25.0), tl, query_time=25.0, max_budget=25)
    assert short_sel.strategy == "M3-Focus-short"
    assert len(short_sel.point_timestamps) <= 25
    assert max(short_sel.point_timestamps) <= 25.0

    bundle = _bundle([(0.0, 30.0), (60.0, 90.0), (120.0, 150.0)], qt=220.4567)
    focus_sel = select_m3_focus(
        bundle,
        tl,
        query_time=220.4567,
        bg_frames=6,
        clip_frames=5,
        tail_seconds=35.0,
        tail_frames=7,
        max_budget=25,
    )
    assert focus_sel.strategy == "M3-Focus"
    assert len(focus_sel.point_timestamps) <= 25
    assert all(0.0 <= t <= 220.4567 for t in focus_sel.point_timestamps)
    assert any(t >= 185.0 for t in focus_sel.point_timestamps)


def test_query_expansion_and_listwise_reranker(tmp_path: Path) -> None:
    variants = expand_retrieval_query("Where did I put the drill on the table?")
    assert variants[0] == "Where did I put the drill on the table?"
    assert any("screwdriver" in v for v in variants)
    assert any("workbench" in v for v in variants)
    assert expand_retrieval_query("   ") == []

    clips = [
        ClipMemory(clip_id="c1", video_id="v1", date="DAY1", source_path="a.mp4", start_time=0.0, end_time=30.0, visual_caption="walked past table"),
        ClipMemory(clip_id="c2", video_id="v1", date="DAY1", source_path="a.mp4", start_time=30.0, end_time=60.0, visual_caption="put yellow mug in sink"),
        ClipMemory(clip_id="c3", video_id="v1", date="DAY1", source_path="a.mp4", start_time=60.0, end_time=90.0, visual_caption="put black screwdriver on shelf"),
    ]

    calls = {"n": 0}

    def _create(**_: object) -> SimpleNamespace:
        calls["n"] += 1
        msg = SimpleNamespace(content='{"selected": [3, 99, 2], "reason": "c3 matches screwdriver"}')
        usage = SimpleNamespace(prompt_tokens=120, completion_tokens=18)
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)], usage=usage)

    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=_create)))
    reranker = ClipListwiseReranker(cache_dir=tmp_path / "rerank", client=fake_client)
    picked, stats = reranker.rerank("Where is the black screwdriver?", clips, top_k=3)
    assert [c.clip_id for c in picked] == ["c3", "c2", "c1"]
    assert stats["input_tokens"] == 120 and stats["output_tokens"] == 18 and calls["n"] == 1

    # Second identical call hits disk cache cleanly.
    picked2, _ = reranker.rerank("Where is the black screwdriver?", clips, top_k=3)
    assert [c.clip_id for c in picked2] == ["c3", "c2", "c1"]
    assert calls["n"] == 1


def test_select_candidate_span_c2_plus() -> None:
    cands = [
        {"id": "c1", "desc": "wooden workbench screwdriver", "start_sec": 12.0, "end_sec": 28.0},
        {"id": "c2", "desc": "kitchen sink yellow sponge", "start_sec": 95.0, "end_sec": 115.0},
    ]
    assert select_candidate_span(cands, "the earlier one") == (12.0, 28.0)
    assert select_candidate_span(cands, "the second one") == (95.0, 115.0)
    assert select_candidate_span(cands, "the yellow sponge near sink") == (95.0, 115.0)
    assert select_candidate_span([], "anything") is None
