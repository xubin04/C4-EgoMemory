from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from egomemory.association import associate_records, canonical_label
from egomemory.memory_builder import (
    MemoryWindow,
    aligned_caption_context,
    aligned_cues,
    normalize_observation,
)
from egomemory.srt_memory import Cue
from egomemory.vlm_client import parse_json_object


def test_parse_json_object_accepts_markdown_fence():
    assert parse_json_object("```json\n{\"scene_summary\": \"desk\"}\n```")[
        "scene_summary"
    ] == "desk"


def test_normalize_observation_clamps_confidence_and_evidence():
    value = normalize_observation(
        {
            "objects": [
                {"label": "phone", "visible_in": ["f0", "f9"], "confidence": 2}
            ]
        }
    )
    assert value["objects"][0]["visible_in"] == ["f0"]
    assert value["objects"][0]["confidence"] == 1.0
    assert value["actions"] == []


def test_caption_context_uses_only_overlapping_cues():
    cues = [
        Cue(10, 12, "before", "test"),
        Cue(14, 16, "inside", "test"),
        Cue(20, 22, "after", "test"),
    ]
    window = MemoryWindow("w", "v", 13, 19)
    context = aligned_caption_context(cues, window)
    assert "inside" in context
    assert "before" not in context
    assert "after" not in context
    assert [cue.text for cue in aligned_cues(cues, window)] == ["inside"]


def test_normalize_accepts_variable_frame_count():
    value = normalize_observation(
        {"objects": [{"label": "marker", "visible_in": ["f4"], "confidence": 0.8}]},
        {"f0", "f1", "f2", "f3", "f4"},
    )
    assert value["objects"][0]["visible_in"] == ["f4"]


def test_association_keeps_two_similar_objects_separate():
    rows = [
        {
            "observation_id": "w1",
            "start_time": 10,
            "end_time": 16,
            "observation": {
                "objects": [
                    {"local_object_id": "o1", "label": "手机", "attributes": {}},
                    {"local_object_id": "o2", "label": "手机", "attributes": {}},
                ],
                "actions": [],
            },
        }
    ]
    linked = associate_records(rows)
    ids = [item["object_id"] for item in linked[0]["observation"]["objects"]]
    assert len(set(ids)) == 2
    assert canonical_label("手机") == "phone"

