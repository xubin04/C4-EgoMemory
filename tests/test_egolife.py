"""Tests for EgoLifeQA (A1_JAKE), official EgoRAG controls, event routing, and frozen videoQA."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from egomemory.datasets import Query, caption, eligible, prepare, read_public, seconds, stamp
from egomemory.egolife import (
    DEEPSEEK,
    POLICIES,
    QWEN,
    REVISION,
    VERSION,
    ArrayView,
    LocalAnswer,
    LockedView,
    SiliconFlow,
    age_bucket,
    causal_documents,
    compare_modes,
    intent,
    mean_cosine,
    merge,
    rank_events,
    rerank,
    retrieve_one,
    score,
    source_plan,
    spans_hit,
    summarize,
    summarize_diary,
    target_points,
    time_weights,
    unique_top,
    validate,
    validate_selection,
    verify_reads,
)


def test_siliconflow_backoff_and_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sleeps: list[float] = []
    monkeypatch.setattr("egomemory.egolife.time.sleep", sleeps.append)
    calls = {"n": 0}

    class _FakeErr(Exception):
        status_code = 429

    class _Completions:
        def create(self, **kwargs):
            calls["n"] += 1
            if calls["n"] < 2:
                raise _FakeErr("rate limited")
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="A"))],
                usage=SimpleNamespace(total_tokens=12),
            )

    api = SiliconFlow(tmp_path / "cache", min_interval=0.0)
    api._client = SimpleNamespace(chat=SimpleNamespace(completions=_Completions()))
    r1, _ = api.complete(QWEN, "sys", "prompt")
    r2, _ = api.complete(QWEN, "sys", "prompt")
    assert r1["text"] == "A" and not r1["cache_hit"]
    assert r2["text"] == "A" and r2["cache_hit"]
    assert sleeps == [1.0]


def test_locked_view_unique_top_and_rerank() -> None:
    hits = [{"id": "c1", "text": "a"}, {"id": "c1", "text": "b"}, {"id": "c2", "text": "c"}]
    assert [h["id"] for h in unique_top(hits, k=2)] == ["c1", "c2"]
    view = LockedView(["c1", "c2"], np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32))
    assert view.search(np.asarray([1.0, 0.0]), top_k=1)[0][0] == "c1"
    assert mean_cosine(np.asarray([1.0, 0.0]), np.asarray([1.0, 0.0])) == pytest.approx(1.0)
    ranked = rerank([{"id": "c1", "text": "red ball"}, {"id": "c2", "text": "blue cup"}], "blue cup", top_k=1)
    assert ranked[0]["id"] == "c2"


def test_dev_controls_metrics_present() -> None:
    root = Path(__file__).resolve().parents[1]
    metrics_csv = root / "results/groundvqa/dev/official_comparison/metrics.csv"
    assert metrics_csv.exists()
    with metrics_csv.open(encoding="utf-8-sig") as f:
        rows = {r["method"]: r for r in csv.DictReader(f)}
    assert "clip/cards/Q" in rows and "clip/bypass/Q" in rows
    assert int(rows["clip/cards/Q"]["valid"]) == 20
    assert int(rows["clip/bypass/Q"]["valid"]) == 20


def test_egolife_prepare_source_plan_merge_and_score(tmp_path: Path) -> None:
    root = tmp_path / "jake"
    qa_dir = root / "EgoLifeQA"
    qa_dir.mkdir(parents=True)
    record = {
        "ID": "Q1",
        "query_time": {"date": "DAY2", "time": "10000000"},
        "target_time": {"date": "DAY1", "time": "09001000"},
        "question": "Where was my bag?",
        "choice_a": "Desk",
        "choice_b": "Bed",
        "choice_c": "Car",
        "choice_d": "Sofa",
        "answer": "A",
        "type": "EntityLog",
        "last_time": True,
        "need_audio": False,
        "need_name": False,
    }
    (qa_dir / "EgoLifeQA_A1_JAKE.json").write_text(json.dumps([record]), encoding="utf-8")
    srt_dir = root / "EgoLifeCap/DenseCaption/A1_JAKE/DAY1"
    srt_dir.mkdir(parents=True)
    (srt_dir / "A1_JAKE_DAY1_09000000.srt").write_text(
        "1\n00:00:01,000 --> 00:00:15,000\nPut the bag on the desk.\n",
        encoding="utf-8",
    )
    info = prepare(root)
    assert info["clips"] == 1
    public = read_public(root / "public.jsonl")
    assert len(public) == 1

    plans = list(source_plan(["A1_JAKE/DAY1/DAY1_A1_JAKE_09000000.mp4"]))
    assert len(plans) == 1 and plans[0]["start"] == seconds("09000000")

    model_out = tmp_path / "model"
    assert target_points(record["target_time"]) == [(1, seconds("09001000"))]
    assert age_bucket(1000) == "<2h"

    clip = json.loads((root / "clips.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert eligible(clip, public[0])
    assert "bag" in caption(clip, "both")
    pred = {
        "id": "Q1",
        "day": 2,
        "time": "10000000",
        "predicted": "A",
        "evidence": [{"id": clip["id"], "day": 1, "start": clip["start"], "end": clip["end"], "source": clip["source"]}],
        "route_calls": [{"tokens": 50, "ms": 20}],
        "retrieval_ms": 5.0,
        "fallback": False,
    }
    scored = score(record, pred, {clip["id"]: clip}, "both")
    assert scored["correct"] and scored["hit"] and scored["joint"]
    summary = summarize([scored], "All", 36.0)
    assert summary["accuracy_pct"] == 100.0 and summary["hits"] == 1

    # Verify merge() & compare_modes()
    (root / "inventory.json").write_text(json.dumps({"version": 1}), encoding="utf-8")
    merged_out = tmp_path / "merged"
    part_file = merged_out / "parts" / "k1" / f"{plans[0]['id']}.json"
    part_file.parent.mkdir(parents=True)
    part_file.write_text(
        json.dumps({"id": plans[0]["id"], "source": plans[0]["source"], "config": "k1", "text": "walking in kitchen"}),
        encoding="utf-8",
    )
    merge(root, merged_out, plans, "k1")
    assert (merged_out / "caption_config.json").exists()

    base_meta = {"upstream": REVISION, "policy": "mix", "kind": "both", "model": QWEN, "rotation": 0, "adapter": "a", "answer_mode": "captions"}
    vid_meta = {**base_meta, "answer_mode": "video"}
    raw_row = {"id": "Q1", "time": "10000000", "day": 2, "evidence": pred["evidence"], "route_calls": []}
    s_cap = {**scored, "correct": False, "card_count": 1, "caption_fallback": False, "category": "EntityLog"}
    s_vid = {**scored, "correct": True, "card_count": 1, "caption_fallback": False, "category": "EntityLog"}
    paired = compare_modes((base_meta, [raw_row], [s_cap]), (vid_meta, [raw_row], [s_vid]))
    assert paired[0]["gained"] == 1 and paired[0]["delta_pp"] == 100.0


def test_jake_events_and_diary() -> None:
    assert VERSION == "jake-events-v1"
    assert "event_window" in POLICIES
    q = Query(id="Q2", day=2, time="15000000", question="Yesterday morning how many times did I drink?", choices={"A": "1", "B": "2", "C": "3", "D": "4"})
    parsed = intent(q)
    assert parsed.target_days == (1,)
    assert parsed.is_count

    clips = [
        {"id": "c1", "day": 1, "start": 8 * 3600, "end": 8 * 3600 + 30, "cues": [{"kind": "visual", "text": "drank water"}]},
        {"id": "c2", "day": 2, "start": 9 * 3600, "end": 9 * 3600 + 30, "cues": [{"kind": "visual", "text": "opened door"}]},
        {"id": "c3", "day": 2, "start": 16 * 3600, "end": 16 * 3600 + 30, "cues": [{"kind": "visual", "text": "future clip"}]},
    ]
    ranked = retrieve_one(clips, q, [0.8, 0.8, 0.99], policy="event_window")
    assert all(c["id"] != "c3" for c in ranked)
    assert ranked[0]["id"] == "c1"

    diary = summarize_diary(clips[:2], ["drank water", "opened door"])
    validate(diary, clips[:2], ["drank water", "opened door"])
    assert len(causal_documents(diary, q)["hours"]) == 2


def test_jake_videoqa_invariants(tmp_path: Path) -> None:
    q = Query(id="Q1", day=1, time="09003000", question="Q?", choices={"A": "a", "B": "b", "C": "c", "D": "d"})
    c1 = {"id": "c1", "day": 1, "start": 0, "end": 30}
    validate_selection([c1], q)
    verify_reads([c1], [{"id": "c1"}], "video")
    with pytest.raises(ValueError):
        verify_reads([c1], [{"id": "c_other"}], "video")

    torch = pytest.importorskip("torch")
    _ = torch
    ans = LocalAnswer(model=lambda p: "OK")
    assert ans.complete("hi") == "OK"
