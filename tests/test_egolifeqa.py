import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from caption_jake_egogpt import merge, source_plan
from score_egolifeqa import score, summarize, target_points

from egomemory.egolifeqa import Query, eligible, public_query, read_srt, seconds, stamp
from egomemory.jake_retrieval import (
    CuePool,
    NativeSearch,
    answer_one,
    retrieve_one,
    route,
    route_summaries,
)
from egomemory.official_egorag import digest, write_json


def question():
    return Query(
        "7", 2, "11100050", "What was on the desk?", "桌上有什么？", tuple("abcd")
    )


def clips():
    return [
        {
            "id": f"DAY{day}-{stamp(start)}-{stamp(start + 30)}",
            "day": day,
            "start": start,
            "end": start + 30,
            "source": f"f{i}.mp4",
            "cues": [
                {"kind": "visual", "text": f"clip {i}", "end_ms": (start + 30) * 1000}
            ],
        }
        for i, (day, start) in enumerate(
            [(1, 79020), (2, 39000), (2, 40170), (2, 40200), (3, 2)]
        )
    ]


def test_time_and_private_fields():
    row = dict(
        ID="1",
        question="Where?",
        question_chinese="哪里？",
        query_time={"date": "DAY2", "time": "11100050"},
        type="Thing",
        answer="B",
        keywords="secret",
        last_time=True,
        reason="secret",
        trigger="secret",
        target_time="secret",
        **{f"choice_{c}": c for c in "abcd"},
    )
    q = public_query(row)
    assert "secret" not in str(asdict(q))
    assert seconds(q.time) == 40200
    assert [eligible(c, q) for c in clips()] == [True, True, True, False, False]
    with pytest.raises(ValueError):
        seconds("12600000")


def test_srt_absolute_offset_and_irregular_sources(tmp_path):
    path = tmp_path / "A1_JAKE_DAY1_11000000.srt"
    path.write_text("1\n00:09:59,100 --> 00:10:01,200\n甲\nA\n", encoding="utf8")
    assert list(read_srt(path)) == [(40199100, 40201200, "1", ["甲", "A"])]
    paths = [
        "A1_JAKE/DAY1/DAY1_A1_JAKE_" + x + ".mp4"
        for x in (
            "11094208",
            "11100000",
            "11125916",
            "11130000",
            "11145407",
            "11145415",
        )
    ]
    plans = list(source_plan(paths))
    assert len(plans) == 4
    assert plans[0]["start"] == 40183 and plans[0]["end"] == 40200
    assert plans[0]["offset"] == pytest.approx(40182.4)
    assert plans[1]["end"] == 40230


def test_model_merge_does_not_copy_human_text(tmp_path):
    src, dest = tmp_path / "input", tmp_path / "gen"
    src.mkdir()
    for filename in ("inventory.json", "public.jsonl"):
        (src / filename).write_text("{}", encoding="utf8")
    (src / "clips.jsonl").write_text("human captions", encoding="utf8")
    plan = list(source_plan(["A1_JAKE/DAY1/DAY1_A1_JAKE_11100000.mp4"]))
    with pytest.raises(FileNotFoundError):
        merge(src, dest, plan, "v1")
    write_json(
        dest / "parts/v1" / (plan[0]["id"] + ".json"),
        dict(**plan[0], config="v1", text="generated"),
    )
    merge(src, dest, plan, "v1")
    assert "human captions" not in (dest / "clips.jsonl").read_text(encoding="utf8")
    assert (
        json.loads((dest / "clips.jsonl").read_bytes())["cues"][0]["text"]
        == "generated"
    )


def test_targets_and_strict_score():
    assert target_points(
        {"date": "Day1", "time": "11360904DAY2_10453312DAY3_11235811"}
    ) == [(1, 41769), (2, 38733), (3, 41038)]
    assert target_points({"date": "DAY2", "time_list": ["11100002", "11100001"]}) == [
        (2, 40200)
    ]
    q = question()
    record = dict(
        ID=q.id,
        query_time={"date": "DAY2", "time": q.time},
        question=q.question,
        question_chinese=q.chinese,
        **{f"choice_{k}": k for k in "abcd"},
        answer="A",
        target_time={"date": "DAY2", "time": "11095912"},
        type="EntityLog",
        last_time=False,
        need_name=False,
        need_audio=False,
    )
    bank = {c["id"]: c for c in clips()}
    pred = {
        "day": q.day,
        "time": q.time,
        "id": q.id,
        "evidence": [clips()[2]],
        "predicted": "INVALID",
        "fallback": False,
        "route_calls": [],
        "retrieval_ms": 10,
    }
    row = score(record, pred, bank, "both")
    assert row["hit"] and not row["correct"]
    assert summarize([row], "test")["invalid"] == 1
    with pytest.raises(ValueError):
        score(record, dict(pred, evidence=[clips()[3]]), bank, "both")
    with pytest.raises(ValueError):
        score(record, dict(pred, evidence=pred["evidence"] * 2), bank, "both")


def test_coarse_routing_is_causal():
    cs = clips()
    values = [1, 0, 0.5, 1000, 1000]
    docs = [str(i) for i in range(5)]
    days, hours, summaries = route_summaries(question(), cs, docs, [0, 1, 2], values)
    assert days == {1: [0], 2: [1, 2]}
    assert hours[-1]["end_time"] == 11100050
    assert [d["date"] for d in summaries] == [1]
    assert route(cs, [0, 1, 2], values, 1, 1)[0] == [0]


def test_cue_aggregator_cannot_include_future(tmp_path):
    cs = clips()
    cs[0]["cues"].append({"text": "second"})
    seq = [e["text"] for c in cs for e in c["cues"]]
    write_json(tmp_path / "cues.json", {"fingerprint": digest(seq)})
    np.save(tmp_path / "cues.npy", np.array([[0], [1], [2], [3], [100], [200]]))
    obj = CuePool(tmp_path, cs)
    best, offsets = obj.best([0, 1, 2], np.array([1]))
    assert offsets.tolist() == [1, 0, 0] and best.ravel().tolist() == [1, 2, 3]
    with pytest.raises(ValueError):
        obj.best([0, 2], np.array([1]))


class DeterministicBackend:
    """Fixture for testing pinned control flow. These values are never scored as model outputs."""

    def complete(self, model, system, prompt, limit, **kwargs):
        import re

        if "Keywords:" in system:
            result = "Keywords: [desk]\nSearch Time Range: [DAY2 11100000]"
        elif "ID: <id>" in system:
            result = "ID: " + re.findall(r"DAY\d-\d{8}-\d{8}_0", prompt)[0]
        elif "multiple days" in system:
            result = "[2]"
        elif "HHMMSSFF" in system:
            result = "[00000000]\n[11100000]"
        else:
            result = "B"
        return {"text": result}, False


def test_pinned_ragagent_regular_and_last():
    import os

    path = os.getenv("EGORAG_TEST_ROOT")
    if not path:
        pytest.skip("Set EGORAG_TEST_ROOT to run upstream integration")
    from dataclasses import replace

    from egomemory.official_egorag import upstream

    cs = clips()
    docs = [str(c["id"]) for c in cs]
    vectors = np.array([[1.0, i] for i in range(len(cs))])
    with upstream(Path(path)) as (module, _, _):
        for last in (False, True):
            q = replace(
                question(),
                question="When was the last time I used the desk?" if last else "Desk?",
            )
            bank = (cs, [q], docs, vectors, np.array([[1.0, 0.0]]))
            result = retrieve_one(
                module,
                bank,
                0,
                "native",
                DeterministicBackend(),
                "stub",
                lambda _: np.array([[1.0, 0.0]]),
            )
            assert not result["fallback"]
            assert len(result["evidence"]) == (1 if last else 2)
            assert all(eligible(e, q) for e in result["evidence"])
            if last:
                assert result["evidence"][0]["day"] == 1
            table = {c["id"]: (c, t) for c, t in zip(cs, docs)}
            result = answer_one(
                module, q, result, table, DeterministicBackend(), "stub", 1
            )
            assert result["predicted"] == "C"


def test_incomplete_hour_excludes_future_daily_and_hourly_text():
    from types import SimpleNamespace

    from egomemory.jake_diary import causal_documents, validate
    from egomemory.jake_diary import summarize as build

    class Echo:
        def complete(self, model, system, prompt, limit, **kwargs):
            return {"text": prompt}, False

    cs = clips()
    docs = [
        "yesterday",
        "current first",
        "current latest",
        "future within hour",
        "tomorrow",
    ]
    events = SimpleNamespace(
        system_message_min="min", system_message_hour="hour", system_message_day="day"
    )
    diary = build(cs, docs, events, Echo(), "stub", 2)
    validate(diary, cs, docs)
    hours, days = causal_documents(question(), list(range(len(cs))), cs, docs, diary)
    assert "future" not in str(hours + days) and "tomorrow" not in str(hours + days)
    assert "current latest" in str(hours) and "current first" in str(hours)
    assert "yesterday" in str(days)
    assert all(x["date"] == 1 for x in days)
    assert hours[-1]["end_time"] == 11100050
    diary["days"][0]["end"] -= 30
    with pytest.raises(ValueError):
        validate(diary, cs, docs)


def test_bad_cue_offsets_and_untrusted_last_time_ids(tmp_path):

    cs = clips()
    db = NativeSearch(None, cs, ["doc"] * len(cs), None, [0, 1, 2], None, None)
    db.offered = {cs[1]["id"] + "_0": 1}
    result = db.get_caption(cs[-1]["id"] + "_0")
    assert db.repaired and result["item"]["metadatas"][0]["index"] == 1
    write_json(tmp_path / "cues.json", {"fingerprint": "bad"})
    np.save(tmp_path / "cues.npy", np.ones((5, 2)))
    with pytest.raises(ValueError):
        CuePool(tmp_path, cs)


def test_api_retry_abstention_is_cached_and_no_guess(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import requests

    from egomemory.official_egorag import QWEN, SiliconFlow

    attempts = []

    def reply(url, **kwargs):
        attempts.append(kwargs["json"]["max_tokens"])
        return SimpleNamespace(
            status_code=200,
            json=lambda: {
                "choices": [
                    {"message": {"content": "truncated"}, "finish_reason": "length"}
                ],
                "usage": {
                    "total_tokens": 4,
                    "prompt_tokens": 3,
                    "completion_tokens": 1,
                },
            },
        )

    monkeypatch.setenv("SILICONFLOW_API_KEY", "unit-test-only")
    monkeypatch.setattr(requests, "post", reply)
    monkeypatch.setattr("egomemory.official_egorag.time.sleep", lambda t: None)
    call = (QWEN, "system", "question", 512)
    item, cached = SiliconFlow(tmp_path).complete(*call, final=True)
    assert item["text"] == "NO_OPTION" and item["format_retry"] and not cached
    assert attempts == [512, 16, 32, 32]
    assert SiliconFlow(tmp_path, offline=True).complete(*call, final=True) == (
        item,
        True,
    )
    assert "unit-test-only" not in next(tmp_path.glob("*.json")).read_text(
        encoding="utf8"
    )


def test_preview_diary_limits_and_cache_independence():
    from types import SimpleNamespace

    from egomemory.jake_diary import summarize as build

    class Record:
        def complete(self, model, system, prompt, limit, **kwargs):
            return {"text": prompt, "limit": limit}, False

    events = SimpleNamespace(
        system_message_min="short", system_message_hour="hour", system_message_day="day"
    )
    result = build(clips(), ["sample"] * 5, events, Record(), "stub", 2)
    assert {x["usage"][0]["limit"] for x in result["days"]} == {3072}
    assert {x["usage"][0]["limit"] for x in result["hours"]} == {1800}
