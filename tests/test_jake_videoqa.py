"""Integration checks for the video path. Test doubles are never benchmark predictions."""

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from caption_jake_egogpt import source_plan

from egomemory.egolifeqa import Query
from egomemory.jake_retrieval import retrieve_one
from egomemory.jake_videoqa import (
    LocalAnswer,
    answer_video,
    merge_parts,
    part_key,
    source_id,
    validate_selection,
    verify_reads,
)
from egomemory.official_egorag import upstream, write_json


def data():
    plans = list(
        source_plan(
            [
                f"A1_JAKE/DAY1/DAY1_A1_JAKE_{time}.mp4"
                for time in ("11094208", "11100000", "11103000", "11110000")
            ]
        )
    )
    table = {p["id"]: (p, "clip-" + str(i)) for i, p in enumerate(plans)}
    q = Query(
        "1",
        1,
        "11110000",
        "When was the last time I visited?",
        "上次何时？",
        tuple("abcd"),
    )
    return plans, table, q, {"id": "1", "time": q.time, "day": 1, "evidence": plans[:3]}


def trace(p):
    return {
        "id": p["id"],
        "frame_times": [p["start"]],
        "frame_idx": [0],
        "source_hash": "a" * 64,
        "samples": 16000,
        "ms": 5,
    }


def test_video_bounds_and_read_count():
    plans, table, q, row = data()
    validate_selection(q, row, table)
    for bad in (
        [plans[-1]],
        [plans[0], plans[0]],
        [],
        [dict(plans[0], source="../foreign.mp4")],
    ):
        with pytest.raises(ValueError):
            validate_selection(q, dict(row, evidence=bad), table)
    t = trace(plans[0])
    verify_reads(plans[:1], [t], "video")
    for wrong in (
        [],
        [dict(t, frame_times=[plans[0]["end"]])],
        [dict(t, samples=480001)],
    ):
        with pytest.raises(ValueError):
            verify_reads(plans[:1], wrong, "video")


class FakeBackend:
    def __init__(self):
        self.inputs = []

    def complete(self, model, system, prompt, limit, **kwargs):
        self.inputs.append(prompt)
        if "Keywords:" in system:
            answer = "Keywords: [desk]"
        elif "multiple days" in system:
            answer = "[1]"
        elif "HHMMSSFF" in system:
            answer = "[11094300]\n[11100000]"
        else:
            answer = "C"
        return {"text": answer}, False


@pytest.fixture()
def module():
    path = os.getenv("EGORAG_TEST_ROOT")
    if not path:
        pytest.skip("Needs pinned EgoRAG checkout")
    with upstream(Path(path)) as (agent, _, _):
        yield agent


def test_paper3_for_last_question_uses_rewritten_query_and_top_three(module):
    plans, table, q, _ = data()
    backend = FakeBackend()
    inputs = []

    def embed(keywords):
        inputs.extend(keywords)
        return np.array([[1.0, 0]])

    vectors = np.array([[1.0, 2.0], [0.3, 0.9], [0.9, 0.1], [1.0, 0.0]])
    bank = plans, [q], [v[1] for v in table.values()], vectors, np.array([[0.0, 1.0]])
    result = retrieve_one(module, bank, 0, "paper3", backend, "fixture", embed)
    assert inputs == ["desk"]
    assert len(backend.inputs) == 3 and result["fallback"]
    assert [r["id"] for r in result["evidence"]] == [plans[i]["id"] for i in (0, 2, 1)]
    assert "clip-3" not in str(backend.inputs)


@pytest.mark.parametrize(
    "mode,accepted", [("video", True), ("video", False), ("captions", False)]
)
def test_pinned_model_video_evidence_and_fallback(module, mode, accepted):
    plans, table, q, row = data()
    api = FakeBackend()
    prompts = []

    def read(plan, prompt):
        prompts.append(prompt)
        accepted_here = accepted and plan == plans[1]
        return (
            "I can provide evidence. Evidence: desk"
            if accepted_here
            else "I can't provide evidence."
        ), trace(plan)

    result = answer_video(module, q, row, table, read, api, "fixture", mode)
    assert result["predicted"] == "C" and len(api.inputs) == 1
    assert all(q.question in t for t in prompts)
    assert len(prompts) == (3 if mode == "video" else 0)
    assert result["caption_fallback"] == (mode == "video" and not accepted)
    assert result["card_ids"] == ([source_id(plans[1])] if accepted else [])
    assert ("clip-0" in api.inputs[0]) == (not accepted)
    assert "clip-3" not in api.inputs[0]
    if accepted:
        assert "desk" in api.inputs[0] and "DAY1_11100000_11103000" in api.inputs[0]
    elif mode == "video":
        empty = FakeBackend()
        answer_video(module, q, row, table, None, empty, "fixture", "captions")
        assert empty.inputs == api.inputs


def test_video_pair_requires_identical_frozen_inputs():
    from score_egolifeqa import compare_modes

    _, _, _, row = data()
    row["route_calls"] = []
    meta = {
        "policy": "mix",
        "kind": "both",
        "model": "fixture",
        "adapter": "test",
        "rotation": 0,
        "upstream": "test",
        "answer_mode": "captions",
    }
    scores = {
        "correct": False,
        "category": "EntityLog",
        "card_count": 0,
        "caption_fallback": False,
        "hit": True,
        "joint": False,
    }
    a = (meta, [row], [scores])
    b = (
        dict(meta, answer_mode="video"),
        [row],
        [dict(scores, correct=True, card_count=1, joint=True)],
    )
    assert compare_modes(a, b)[0]["gained"] == 1
    with pytest.raises(ValueError):
        compare_modes(
            a, (b[0], [dict(row, evidence=list(reversed(row["evidence"])))], b[2])
        )


def test_answer_template_and_invalid_reply():
    torch = pytest.importorskip("torch")

    class Template:
        roles = ("user", "assistant")

        def __init__(self):
            self.turns = []

        def append_message(self, role, message):
            self.turns.append((role, message))

        def get_prompt(self):
            return self.system + " " + self.turns[0][1]

    class Tokenizer:
        eos_token_id = 9

        def __call__(self, prompt, **kwargs):
            assert prompt == "<|im_start|>system\nsystem content"
            return SimpleNamespace(input_ids=torch.tensor([[2, 3]]))

        def batch_decode(self, *args, **kwargs):
            return ["error"]

    def generate(tokens, **kwargs):
        assert not kwargs["do_sample"] and kwargs["max_new_tokens"] == 16
        return torch.tensor([[1]])

    engine = SimpleNamespace(
        tokenizer=Tokenizer(), device="cpu", model=SimpleNamespace(generate=generate)
    )
    obj = LocalAnswer(engine, Template())
    out, cached = obj.complete("fixture", "system", "content", 512, final=True)
    assert not cached and out["text"] == "NO_OPTION" and out["tokens"] == 3


def test_merge_rejects_partial_and_tampered_results(tmp_path):
    from dataclasses import replace

    _, table, q, row = data()
    jobs = [(replace(q, id=str(i)), dict(row, id=str(i))) for i in range(500)]
    meta = {"index": {"fingerprint": "test"}}
    args = (jobs, table, meta, tmp_path, "captions", "fixture")
    with pytest.raises(ValueError):
        merge_parts(jobs[:-1], *args[1:])
    with pytest.raises(FileNotFoundError):
        merge_parts(*args)
    for query, r in jobs:
        key = part_key(query, r, "captions", "fixture", "test")
        path = tmp_path / "parts" / (key + ".json")
        record = dict(
            r,
            key=key,
            answer_mode="captions",
            model="fixture",
            predicted="INVALID",
            video_reads=[],
            caption_fallback=False,
            answer_calls=[{"ms": 1}],
        )
        write_json(path, record)
    merge_parts(*args)
    assert json.loads((tmp_path / "run.json").read_bytes())["generation_ms"] == 500
    write_json(path, dict(record, day=2))
    with pytest.raises(ValueError):
        merge_parts(*args)
