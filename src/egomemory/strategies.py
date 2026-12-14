"""Evidence selection strategies (M0, M1, M2, M2-EgoRAG, and AC Focus readouts)."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Sequence

from .clarify import needs_count
from .video import VideoTimeline


@dataclass(frozen=True)
class EvidenceSelection:
    strategy: str
    point_timestamps: list[float] = field(default_factory=list)
    interval_timestamps: list[tuple[float, float]] = field(default_factory=list)
    evidence_bundle: Any = None
    trace: dict[str, Any] = field(default_factory=dict)


def _floor_ms(value: float) -> float:
    return math.floor(float(value) * 1000.0 + 1e-9) / 1000.0


def select_m0(timeline: VideoTimeline, query_time: float) -> EvidenceSelection:
    cutoff = min(max(timeline.start, query_time), timeline.end)
    return EvidenceSelection(
        strategy="M0",
        point_timestamps=[_floor_ms(cutoff)],
        trace={"cutoff": cutoff},
    )


def select_m1(
    timeline: VideoTimeline,
    query_time: float,
    num_frames: int = 64,
    start_time: float = 0.0,
) -> EvidenceSelection:
    lo = max(timeline.start, start_time)
    hi = min(timeline.end, query_time)
    return EvidenceSelection(
        strategy="M1",
        point_timestamps=timeline.sample_uniform(lo, hi, num_frames),
        trace={"start": lo, "cutoff": hi, "frames": num_frames},
    )


def select_m2(
    timeline: VideoTimeline,
    query_time: float,
    top_intervals: Sequence[tuple[float, float]],
    frames_per_interval: int = 3,
) -> EvidenceSelection:
    valid_intervals: list[tuple[float, float]] = []
    points: list[float] = []
    for start, end in top_intervals:
        lo = max(timeline.start, float(start))
        hi = min(timeline.end, float(end), query_time)
        if hi <= lo:
            continue
        valid_intervals.append((round(lo, 3), _floor_ms(hi)))
        points.extend(timeline.sample_uniform(lo, hi, frames_per_interval))
    if not points:
        return select_m0(timeline, query_time)
    return EvidenceSelection(
        strategy="M2",
        point_timestamps=sorted(set(points)),
        interval_timestamps=valid_intervals,
        trace={"intervals": len(valid_intervals)},
    )


def select_m2_egorag(
    bundle: Any,
    timeline: VideoTimeline,
    query_time: float,
    frames_per_clip: int = 3,
) -> EvidenceSelection:
    intervals = [
        (float(clip.start_time), min(float(clip.end_time), query_time))
        for clip in bundle.clips
        if float(clip.end_time) <= query_time + 1e-6
    ]
    if frames_per_clip <= 0:
        valid_intervals = [
            (round(max(timeline.start, s), 3), _floor_ms(min(timeline.end, e, query_time)))
            for s, e in intervals
            if min(timeline.end, e, query_time) > max(timeline.start, s)
        ]
        return EvidenceSelection(
            strategy="M2-text",
            point_timestamps=[],
            interval_timestamps=valid_intervals,
            evidence_bundle=bundle,
            trace=bundle.trace,
        )
    selection = select_m2(timeline, query_time, intervals, frames_per_interval=frames_per_clip)
    return EvidenceSelection(
        strategy=bundle.strategy,
        point_timestamps=selection.point_timestamps,
        interval_timestamps=intervals,
        evidence_bundle=bundle,
        trace=bundle.trace,
    )


def fits_three_clips(timeline: VideoTimeline, query_time: float) -> bool:
    cutoff = min(max(timeline.start, query_time), timeline.end)
    return (cutoff - timeline.start) <= 90.0 + 1e-6


def _clip_points(
    timeline: VideoTimeline,
    spans: Sequence[tuple[float, float]],
    query_time: float,
    total_budget: int = 64,
    tail_seconds: float = 0.0,
) -> list[float]:
    capped_hi = min(timeline.end, query_time)
    safe_spans = [
        (max(timeline.start, float(s)), min(capped_hi, float(e)))
        for s, e in spans
        if min(capped_hi, float(e)) > max(timeline.start, float(s))
    ]
    tail_pts: list[float] = []
    span_budget = total_budget
    if tail_seconds > 0 and total_budget > 8:
        tail_lo = max(timeline.start, capped_hi - tail_seconds)
        tail_budget = max(4, total_budget // 4)
        span_budget = total_budget - tail_budget
        tail_pts = timeline.sample_uniform(tail_lo, capped_hi, tail_budget)
    if not safe_spans:
        return timeline.sample_uniform(timeline.start, capped_hi, total_budget)

    per_span = max(1, span_budget // len(safe_spans))
    pts: list[float] = []
    for idx, (s, e) in enumerate(safe_spans):
        count = span_budget - len(pts) if idx == len(safe_spans) - 1 else per_span
        pts.extend(timeline.sample_uniform(s, e, max(1, count)))
    merged = sorted({t for t in [*pts, *tail_pts] if timeline.start - 1e-6 <= t <= capped_hi + 1e-6})
    return merged[:total_budget]


def visual_readout(
    timeline: VideoTimeline,
    query_time: float,
    question: str,
    spans: Sequence[tuple[float, float]],
    focus: bool = True,
    initial: Sequence[tuple[float, float]] = (),
    budget: int = 64,
) -> EvidenceSelection:
    if focus and fits_three_clips(timeline, query_time):
        pts = timeline.sample_uniform(timeline.start, min(timeline.end, query_time), budget)
        strategy = "M2-Dual-short" if initial else "M2-Focus-short"
        return EvidenceSelection(strategy=strategy, point_timestamps=pts, interval_timestamps=list(spans))

    tail = 60.0 if needs_count(question) else 30.0
    combined = list(spans)
    if initial:
        seen = {(round(s, 3), round(e, 3)) for s, e in combined}
        for s, e in initial:
            key = (round(s, 3), round(e, 3))
            if key not in seen:
                seen.add(key)
                combined.append((s, e))
    pts = _clip_points(
        timeline,
        combined,
        query_time,
        total_budget=budget,
        tail_seconds=tail if focus else 0.0,
    )
    strategy = "M2-Dual" if initial else ("M2-Focus" if focus else "M2-Frames")
    return EvidenceSelection(
        strategy=strategy,
        point_timestamps=pts,
        interval_timestamps=[(round(s, 3), round(e, 3)) for s, e in combined],
        trace={"tail_seconds": tail if focus else 0.0, "spans": len(combined)},
    )


def select_m2_causal(
    bundle: Any,
    timeline: VideoTimeline,
    query_time: float,
    frames_per_clip: int = 3,
    active_frames: int = 6,
    fallback_frames: int = 16,
    clip_duration: float = 30.0,
) -> EvidenceSelection:
    cutoff = min(max(timeline.start, query_time), timeline.end)
    clips = list(getattr(bundle, "clips", ()) or ()) if bundle is not None else []
    if not clips:
        pts = timeline.sample_uniform(timeline.start, cutoff, fallback_frames)
        return EvidenceSelection(
            strategy="M2-causal-fallback",
            point_timestamps=pts,
            interval_timestamps=[(round(timeline.start, 3), _floor_ms(cutoff))],
            evidence_bundle=bundle,
            trace=dict(getattr(bundle, "trace", {}) or {}),
        )
    intervals = [
        (float(c.start_time), min(float(c.end_time), cutoff))
        for c in clips
        if float(c.end_time) <= cutoff + 1e-6
    ]
    pts: list[float] = []
    for s, e in intervals:
        if e > s:
            pts.extend(timeline.sample_uniform(s, e, frames_per_clip))
    active_start = max(timeline.start, (cutoff // clip_duration) * clip_duration)
    if cutoff - active_start >= 2.0 and active_frames > 0:
        intervals.append((round(active_start, 3), _floor_ms(cutoff)))
        pts.extend(timeline.sample_uniform(active_start, cutoff, active_frames))
    merged = sorted({t for t in pts if timeline.start - 1e-6 <= t <= cutoff + 1e-6})
    return EvidenceSelection(
        strategy="M2-causal",
        point_timestamps=merged,
        interval_timestamps=intervals,
        evidence_bundle=bundle,
        trace=dict(getattr(bundle, "trace", {}) or {}),
    )


def select_m3_focus(
    bundle: Any,
    timeline: VideoTimeline,
    query_time: float,
    bg_frames: int = 6,
    clip_frames: int = 5,
    tail_seconds: float = 35.0,
    tail_frames: int = 7,
    max_budget: int = 28,
) -> EvidenceSelection:
    cutoff = min(max(timeline.start, query_time), timeline.end)
    clips = list(getattr(bundle, "clips", ()) or ()) if bundle is not None else []
    if not clips or (cutoff - timeline.start) <= 30.0 + 1e-6:
        pts = timeline.sample_uniform(timeline.start, cutoff, min(24, max_budget))
        return EvidenceSelection(
            strategy="M3-Focus-short",
            point_timestamps=pts,
            interval_timestamps=[(round(timeline.start, 3), _floor_ms(cutoff))],
            evidence_bundle=bundle,
            trace={"mode": "short_causal_buffer", **(getattr(bundle, "trace", {}) or {})},
        )

    intervals: list[tuple[float, float]] = []
    pts: list[float] = []
    for c in clips:
        s = max(timeline.start, float(c.start_time))
        e = min(cutoff, float(c.end_time))
        if e > s:
            intervals.append((round(s, 3), round(e, 3)))
            pts.extend(timeline.sample_uniform(s, e, clip_frames))

    if tail_seconds > 0 and tail_frames > 0:
        t_lo = max(timeline.start, cutoff - tail_seconds)
        if cutoff > t_lo:
            intervals.append((round(t_lo, 3), _floor_ms(cutoff)))
            pts.extend(timeline.sample_uniform(t_lo, cutoff, tail_frames))

    if bg_frames > 0:
        pts.extend(timeline.sample_uniform(timeline.start, cutoff, bg_frames))

    merged = sorted({t for t in pts if timeline.start - 1e-6 <= t <= cutoff + 1e-6})
    if len(merged) > max_budget:
        # Uniformly thin while preserving last frame <= cutoff
        step_idx = [round(i * (len(merged) - 1) / (max_budget - 1)) for i in range(max_budget)]
        merged = [merged[i] for i in step_idx]
    return EvidenceSelection(
        strategy="M3-Focus",
        point_timestamps=merged,
        interval_timestamps=intervals,
        evidence_bundle=bundle,
        trace={"frames": len(merged), **(getattr(bundle, "trace", {}) or {})},
    )
