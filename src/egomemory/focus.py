"""Chronological visual readout of an existing EgoRAG Top-3, on a single clock."""
from __future__ import annotations

import math
from collections.abc import Iterable

from .strategies import EvidenceSelection, select_m1
from .video_reader import VideoTimeline
from .visual_review import needs_count

Span = tuple[float, float]


def _union(spans: Iterable[Span]) -> list[Span]:
    merged = []
    for start, end in sorted(spans):
        if end <= start:
            continue
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    return merged


def _grid(spans: list[Span], count: int) -> list[float]:
    """Midpoints on the concatenation of valid recording intervals, skipping gaps."""
    if not spans or not count:
        return []
    step = sum(b - a for a, b in spans) / count
    points = []
    j = 0
    offset = 0.0
    for i in range(count):
        position = (i + 0.5) * step
        while j + 1 < len(spans) and position - offset >= spans[j][1] - spans[j][0]:
            offset += spans[j][1] - spans[j][0]
            j += 1
        points.append(spans[j][0] + (position - offset))
    return points


def fits_three_clips(timeline: VideoTimeline, cutoff: float) -> bool:
    """A short, contiguous prefix can be sampled directly without a retrieval call."""
    return (len(timeline.clips) == 1 and timeline.start < cutoff <= timeline.end
            and cutoff - timeline.start <= 90)


def visual_readout(timeline: VideoTimeline, cutoff: float, question: str,
                   ranked: Iterable[Span], *, focus: bool, budget: int = 64,
                   initial: Iterable[Span] = ()) -> EvidenceSelection:
    """Keep retrieval separate from visual sampling. Never present a gap as evidence."""
    spans = list(ranked)
    prior = list(initial)
    if budget < 4 or not math.isfinite(cutoff) or not timeline.start < cutoff <= timeline.end:
        raise ValueError("Invalid budget or question time")
    if max(len(spans), len(prior)) > 3 or any(
            not timeline.start <= a < b <= cutoff for a, b in spans + prior):
        raise ValueError("Expected up to three strictly historical spans")
    history = _union((clip.start, min(clip.end, cutoff)) for clip in timeline.clips)
    if not history:
        raise ValueError("No recorded history")
    for a, b in spans + prior:
        if not any(lo <= a < b <= hi for lo, hi in history):
            raise ValueError("Retrieved interval crosses a recording gap")
    if not spans and not focus:
        raise ValueError("No retrieved clips")

    def intersect(windows):
        return _union((max(lo, a), min(hi, b)) for a, b in windows for lo, hi in history)

    if not focus:
        points = _grid(_union(spans), budget)
        mode = "M2-Frames"
    elif not spans or sum(b - a for a, b in history) <= 90:
        # The complete prefix fits the nominal 3 x 30 s retrieval capacity.
        if len(timeline.clips) == 1:
            points = select_m1(timeline, cutoff, budget).point_timestamps
        else:
            points = _grid(history, budget)
        mode = "M2-Focus-uniform"
    else:
        # A six-second flank contains the start/end of many boundary actions.
        # Clip padding cannot escape the contiguous recording containing the hit.
        context = _union((max(lo, a - 6), min(hi, b + 6))
                         for a, b in spans for lo, hi in history if lo <= a < b <= hi)
        count = needs_count(question)
        recent = intersect([(history[-1][1] - (60 if count else 30), history[-1][1])])
        anchors = budget // 4
        tail = budget // 2 if count else budget // 4
        # Dual protects the initial candidates lost in semantic reranking,
        # at the cost of replacing the uniform whole-history anchors.
        points = (_grid(_union(prior) if prior else history, anchors) + _grid(recent, tail)
                  + _grid(context, budget - anchors - tail))
        mode = ("M2-Dual" if prior else "M2-Focus") + ("-count" if count else "")
    points = sorted(set(points))
    if not points or any(not timeline.start <= t <= cutoff for t in points):
        raise ValueError("Invalid sampled frame")
    # Only actual frame times are scored. Never count an unsampled interval as seen.
    return EvidenceSelection(strategy=mode, point_timestamps=points)
