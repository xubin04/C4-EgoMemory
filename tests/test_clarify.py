"""Tests for clarification gating, intent preservation, and counting helpers."""

from __future__ import annotations

from pathlib import Path

from egomemory.clarify import (
    clarified_input,
    guarded_followup,
    match_count,
    needs_count,
    parse_followup,
    same_intent,
    select_interval,
    unique_events,
)
from egomemory.datasets import PublicGroundVQAQuestion
from egomemory.video import VideoClip, VideoTimeline


def test_clarification_and_counting_helpers() -> None:
    assert needs_count("How many sheets did I peel?")
    assert not needs_count("Where did I put the drill?")

    assert guarded_followup("Where did I put the kneaded dough?", "Which dough do you mean?") is not None
    assert guarded_followup("Where did I put the red drill I used?", "Which drill?") is None

    assert same_intent("Where did I put the object?", "Where did I place the black drill object?")
    assert not same_intent("Where did I put the drill?", "How many eggs are in the fridge?")

    ask, payload = parse_followup('{"ambiguous": true, "clarification_question": "Which mug?"}')
    assert ask == "Which mug?" and payload["ambiguous"] is True
    assert parse_followup('{"ambiguous": false}')[0] is None

    assert unique_events([3, 1, 3, 2, 1]) == [3, 1, 2]
    assert match_count(4, ["1 time", "2 times", "4 times", "6 times"]) == "C"

    tl = VideoTimeline([VideoClip(path=Path("dummy.mp4"), start=0.0, end=100.0, fps=2.0, frame_count=200)])
    pts = select_interval(tl, 80.0, (20.0, 95.0), count=5)
    assert len(pts) == 5 and max(pts) <= 80.0

    q = PublicGroundVQAQuestion("q1", "dev", "v1", Path("v.mp4"), 100.0, 80.0, "Where is it?", ("A", "B", "C", "D"))
    updated = clarified_input(q, "the red cup")
    assert "Clarification: the red cup" in updated.question
