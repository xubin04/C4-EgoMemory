import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from egomemory.egolifeqa import Query
from egomemory.jake_events import (
    Terms,
    intent,
    rank_events,
    soft_penalty,
    time_interval,
    time_weights,
    window_prefix,
)


def query():
    return Query("1", 3, "00020001", "Which object?", "我昨天拿了什么？", tuple("abcd"))


def test_midnight_prefix_and_short_bank():
    clips = [{"day": 2, "end": t} for t in (85800, 86000, 86220, 86221, 86400)]
    clips.append({"day": 3, "end": 30})
    q = query()
    assert window_prefix(q, clips, list(range(6))) == ([0, 1, 2], "five_minutes")
    assert window_prefix(q, clips, [0, 1]) == ([0, 1], "sparse")
    np.testing.assert_allclose(
        soft_penalty(q, clips, list(range(6)), intent(q)),
        [0, 0, 0, -0.08, -0.08, -0.08],
    )
    recent = replace(q, chinese="刚才我拿了什么？")
    assert not soft_penalty(recent, clips, list(range(6)), intent(recent)).any()
    assert window_prefix(
        replace(q, choices=("morning", "noon", "evening", "night")), clips, [0, 1, 2, 3]
    ) == ([0, 1, 2, 3], "ambiguous")


def test_relative_intervals_and_permutation_invariance():
    now = 2 * 86400 + 17 * 3600
    assert time_interval("An hour and a half ago.", now) == (now - 7200, now - 3600)
    assert time_interval("About half an hour ago", now) == (now - 2700, now - 900)
    assert time_interval("About 2 days 3 hours ago", now) == (
        now - 63 * 3600,
        now - 39 * 3600,
    )
    assert time_interval("The day before yesterday at noon", now) == (
        11 * 3600,
        14 * 3600,
    )
    assert time_interval("Yesterday morning", now) == (
        86400 + 5 * 3600,
        86400 + 12 * 3600,
    )
    assert time_interval("She went out an hour ago", now) is None
    q = replace(
        query(),
        time="17000000",
        choices=("Yesterday morning", "2 hours ago", "3 hours ago", "4 hours ago"),
    )
    clips = [
        {"day": 3, "end": t} for t in (1, 1000, 15 * 3600 + 1800, 16 * 3600, 17 * 3600)
    ]
    for i in range(4):
        r = replace(q, choices=q.choices[i:] + q.choices[:i])
        assert window_prefix(r, clips, list(range(5))) == ([0, 1, 2], "options")


def test_explicit_time_weights_reject_future_and_respect_plans():
    q = replace(
        query(),
        chinese="昨天下午和谁聊天？",
        question="Who did I talk with yesterday afternoon?",
    )
    clips = [
        {"day": d, "end": t} for d, t in ((1, 50000), (2, 50000), (2, 80000), (3, 500))
    ]
    p = intent(q)
    assert p.period == (12, 18) and p.dates == (2,)
    assert time_weights(q, clips, [0, 1, 2], p) == pytest.approx([0.045, 0.165, 0.12])
    with pytest.raises(ValueError):
        time_weights(q, clips, [3], p)
    plan = intent(
        replace(
            q,
            chinese="今天下午有什么计划？",
            question="What is planned for this afternoon?",
        )
    )
    assert plan.dates == () and plan.period is None


def test_repeated_views_can_lose_to_a_separate_episode_only_on_repeat():
    clips = [{"day": d, "start": s} for d, s in [(2, 0), (2, 30), (2, 300), (1, 0)]]
    scores = [0.9, 0.89, 0.87, 0.86]
    assert rank_events(clips, range(4), scores, False) == [0, 1, 2]
    assert rank_events(clips, range(4), scores, True) == [0, 2, 3]
    assert intent(replace(query(), chinese="一般和谁一起吃饭？")).repeat
    assert not intent(query()).repeat


def test_local_term_frequency_cannot_see_later_clips():
    q = replace(query(), chinese="Alice拿了什么雨伞？")
    docs = ["Alice撑雨伞", "Alice拿果汁", "手机"]
    np.testing.assert_allclose(
        Terms(docs).weights(q, [0, 1, 2]),
        Terms(docs + ["雨伞"] * 100).weights(q, [0, 1, 2]),
    )


def test_event_pipeline_excludes_newer_history_before_scoring():
    from types import SimpleNamespace

    from egomemory.jake_retrieval import retrieve_one

    clips = [
        {
            "id": str(k),
            "start": t - 30,
            "end": t,
            "day": 2,
            "source": f"{k}.mp4",
            "cues": [{"cue": str(k), "kind": "visual", "end_ms": t * 1000}],
        }
        for k, t in enumerate([85200, 85600, 86220, 86250])
    ]
    clips.append(dict(clips[-1], id="future", day=3, start=140, end=170))
    q = query()
    x = np.array([[0.1, 0.9], [0.5, 0.5], [0.9, 0.1], [1.0, 0.0], [1.0, 0.0]])
    y = np.array([[1.0, 0.0]])
    bank = clips, [q], ["doc"] * 5, x, y

    def best(valid, query):
        assert valid == [0, 1, 2]
        return x[valid], np.zeros(len(valid), dtype=int)

    def search(view, **kwargs):
        assert view.indices == [0, 1, 2]
        return {
            "metadatas": [{"index": k} for k in [2, 1, 0]],
            "distances": [0.01, 0.3, 0.9],
        }

    module = SimpleNamespace(Chroma=SimpleNamespace(custom_query=search))
    result = retrieve_one(
        module, bank, 0, "event_window", None, "none", cues=SimpleNamespace(best=best)
    )
    assert [x["id"] for x in result["evidence"]] == ["2", "1", "0"]
    assert result["days"] == [2] and not result["fallback"]
