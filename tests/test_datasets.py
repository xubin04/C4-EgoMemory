"""Tests for GroundVQA dataset loading, anti-leakage public view, and hit matching."""

from __future__ import annotations

import json
from pathlib import Path

from egomemory.datasets import (
    evidence_window_hit,
    expand_retrieval_query,
    iter_samples,
    load_groundvqa_split,
)
from egomemory.strategies import EvidenceSelection


def test_expand_retrieval_query_and_window_hit() -> None:
    variants = expand_retrieval_query("Where did I put the drill?")
    assert variants[0] == "Where did I put the drill?"
    assert any("place" in v or "screwdriver" in v for v in variants)

    sel = EvidenceSelection(strategy="M2", point_timestamps=[12.0], interval_timestamps=[(10.0, 15.0)])
    assert evidence_window_hit(sel, [(11.5, 13.0)])
    assert not evidence_window_hit(sel, [(20.0, 25.0)])
    assert evidence_window_hit(sel, [(15.2, 18.0)], tolerance=0.5)


def test_load_groundvqa_split_synthetic(tmp_path: Path) -> None:
    video_file = tmp_path / "clip.mp4"
    video_file.write_bytes(b"")
    qa_json = tmp_path / "dev.json"
    qa_json.write_text(
        json.dumps(
            [
                {
                    "video_id": "v1",
                    "video_path": "clip.mp4",
                    "duration": 100.0,
                    "conversations": [
                        {
                            "question": "What did I pick up?",
                            "choices": ["Cup", "Book", "Pen", "Key"],
                            "answer": "Book",
                            "temporal_windows": [[10.0, 14.0]],
                        }
                    ],
                }
            ]
        ),
        encoding="utf-8",
    )
    videos = load_groundvqa_split(qa_json, split="dev")
    samples = list(iter_samples(videos))
    assert len(samples) == 1
    pub, truth = samples[0].public, samples[0].ground_truth
    assert pub.query_time == 100.0
    assert truth.answer_letter == "B"
    item = pub.answerer_item()
    assert "answer" not in item
    assert item["choice_b"] == "Book"


def test_committed_data_qaego4d_split_consistency() -> None:
    root = Path(__file__).resolve().parents[1] / "data_qaEgo4D"
    dev_json = root / "dev/groundvqa-c4-short-dev-20.json"
    test_json = root / "test/groundvqa-c4-short-test-150.json"
    if not dev_json.exists() or not test_json.exists():
        return
    dev_samples = list(iter_samples(load_groundvqa_split(dev_json, split="dev")))
    test_samples = list(iter_samples(load_groundvqa_split(test_json, split="test")))
    assert len(dev_samples) == 20
    assert len(test_samples) == 150
