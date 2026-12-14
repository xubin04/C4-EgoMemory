from pathlib import Path
from types import SimpleNamespace

import pytest

from egomemory.qaego4d import PublicGroundVQAQuestion
from egomemory.visual_review import (
    VisualReview, clarified_input, guarded_followup, match_count, needs_count,
    parse_followup, select_interval, unique_events,
)


def test_closed_history_and_crossing_30s():
    assert select_interval(29, 32, 34) == (26, 34)
    assert select_interval(0, 120, 120) == (32.5, 87.5)
    for bad in [(0, 65, 64), (-1, 2, 3), (0, 0, 4), (0, float("nan"), 5)]:
        with pytest.raises(ValueError):
            select_interval(*bad)


def test_prevent_future_or_wrong_source_before_decoding():
    review = object.__new__(VisualReview)
    q = SimpleNamespace(query_time=54, video_path=Path("a.mp4"))
    review.timeline = SimpleNamespace(end=60, clips=[SimpleNamespace(path=Path("b.mp4"))])
    with pytest.raises(ValueError, match="Unsafe"):
        review.inspect(q, "task", [0, 54.1])
    with pytest.raises(ValueError, match="Wrong source"):
        review.inspect(q, "task", [10])


def test_count_distinct_unit_once_and_reject_bad_evidence():
    times = [29.9, 30.2, 30.4]
    events = [dict(id="s1", frame=0, proof="onset"), dict(id="S1", frame=1, proof="repeat"),
              dict(id="s2", frame=2, proof="other")]
    assert [v["second"] for v in unique_events(events, times)] == [29.9, 30.4]
    with pytest.raises(ValueError):
        unique_events([dict(id="x", frame=-1, proof="bad")], times)
    assert match_count(2, ["three", "two", "one", "four"]) == "B"
    assert match_count(2, ["2", "two", "one", "four"]) is None
    assert match_count(5, ["1", "2", "3", "4"]) is None


def test_router_guard_and_public_query():
    assert needs_count("How many cups were there?")
    assert not needs_count("Where did I put it?")
    assert not guarded_followup("Where was my folder at 1:20?", "Which?")
    assert not guarded_followup("What is the main color of the car?", "Which?")
    assert not guarded_followup("Which?", "")
    assert "blue" not in guarded_followup("What color was it?", "The blue one?")
    with pytest.raises(ValueError):
        parse_followup(dict(ask=True, followup=""))
    q = PublicGroundVQAQuestion("id", "dev", "v", Path("a.mp4"), 40, 22, "Where?", ("A","B","C","D"))
    r = clarified_input(q, "The earlier one.")
    assert r.query_time == q.query_time and r.question != q.question
    assert "annotation" not in r.answerer_item()
    assert "temporal_windows" not in r.answerer_item()



def test_rephrase_requires_semantic_type():
    from egomemory.visual_review import same_intent
    assert not same_intent("Where did the mug go?", "Which mug did I use?")
    assert same_intent("Where did it go?", "Where did the mug go?")
    assert same_intent("How many cups were on the table?", "How many blue cups were there?")
