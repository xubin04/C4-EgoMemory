"""Tests for VLM JSON parsing, query rewriter caching, and QA answerer caching."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from egomemory.memory import ClipMemory, HierarchicalMemoryBank
from egomemory.retrieval import HierarchicalEgoRAG
from egomemory.strategies import select_m2_egorag
from egomemory.video import VideoClip, VideoTimeline
from egomemory.vlm import (
    EgoRAGQueryRewriter,
    QwenACAnswerer,
    VisionLanguageClient,
    _parse_answer,
    _question_prompt,
    parse_json_object,
)


class _DummyCompletions:
    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.calls = 0

    def create(self, **kwargs):
        self.calls += 1
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=self.reply))],
            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15),
        )


class _DummyClient:
    def __init__(self, reply: str) -> None:
        self.chat = SimpleNamespace(completions=_DummyCompletions(reply))


def test_parse_json_and_vlm_client() -> None:
    parsed = parse_json_object('```json\n{"summary": "picked mug", "entities": ["mug"]}\n```')
    assert parsed["summary"] == "picked mug"

    client = _DummyClient('{"summary": "washed cup", "entities": ["cup"], "events": [], "state_changes": [], "location": "kitchen"}')
    vlm = VisionLanguageClient(client=client)
    res = vlm.extract([(1.0, np.zeros((32, 32, 3), dtype=np.uint8))], 0.0, 6.0)
    assert res.payload["summary"] == "washed cup"
    assert res.input_tokens == 10

    cap_client = _DummyClient('{"caption": "boiling kettle", "structured_memory": ["boiled water"], "entities": ["kettle"], "events": ["boil"], "state_changes": []}')
    cap_vlm = VisionLanguageClient(client=cap_client)
    cap_res = cap_vlm.caption_clip([(2.0, np.zeros((32, 32, 3), dtype=np.uint8))], 0.0, 30.0, cues_text="kettle whistle")
    assert cap_res.payload["caption"] == "boiling kettle"


def test_query_rewriter_and_answerer_cache(tmp_path: Path) -> None:
    rw_client = _DummyClient('{"queries": ["blue coffee mug", "kitchen sink mug"]}')
    rewriter = EgoRAGQueryRewriter(tmp_path / "rw", client=rw_client)
    first = rewriter.rewrite("Where is the mug?")
    second = rewriter.rewrite("Where is the mug?")
    assert not first.cache_hit and second.cache_hit
    assert rw_client.chat.completions.calls == 1
    assert "blue coffee mug" in first.rewritten_queries

    ans, reason = _parse_answer('{"answer": "C", "reason": "shown on counter"}')
    assert ans == "C" and "counter" in reason
    prompt = _question_prompt({"question": "Where?", "choice_a": "A", "choice_b": "B", "choice_c": "C", "choice_d": "D"})
    assert "Choices:" in prompt

    tl = VideoTimeline([VideoClip(path=tmp_path / "x.mp4", start=0.0, end=60.0, fps=2.0, frame_count=120)])
    bank = HierarchicalMemoryBank([ClipMemory(clip_id="c1", video_id="V1", date="DAY1", source_path="x.mp4", start_time=0.0, end_time=30.0, visual_caption="mug on desk")], [], [])
    bundle = HierarchicalEgoRAG(bank).retrieve("mug", "V1", "DAY1", 60.0)
    sel = select_m2_egorag(bundle, tl, 60.0)
    # Bypass timeline frame decode by testing with empty point_timestamps and text evidence
    sel_text = type(sel)(strategy="M2", point_timestamps=[], interval_timestamps=sel.interval_timestamps, evidence_bundle=bundle)
    ans_client = _DummyClient('{"answer": "A", "reason": "mug on desk"}')
    answerer = QwenACAnswerer(tmp_path / "ans", verify_evidence=False, client=ans_client)
    item = {"ID": "q1", "query_time": 60.0, "question": "Where?", "choice_a": "desk", "choice_b": "sink", "choice_c": "bed", "choice_d": "car"}
    r1 = answerer.answer(item, sel_text, tl)
    r2 = answerer.answer(item, sel_text, tl)
    assert r1.answer == "A" and not r1.cache_hit
    assert r2.answer == "A" and r2.cache_hit
    assert ans_client.chat.completions.calls == 1
