from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from egomemory.memory_text import group_contiguous_records, structured_memory_text


def test_structured_memory_text_contains_action_and_audio():
    record = {
        "observation": {
            "scene_summary": "meeting room",
            "people": [],
            "objects": [{"label": "phone", "location": "table", "state": "placed"}],
            "actions": [{"actor": "wearer", "action": "places", "object": "phone"}],
            "audio_facts": [{"speaker": "Alice", "content": "I bought a puzzle"}],
            "visible_text": [],
        }
    }
    text = structured_memory_text(record)
    assert "phone" in text
    assert "places" in text
    assert "Alice" in text


def test_group_contiguous_records_preserves_gaps():
    rows = [
        {"observation_id": "a", "video_id": "v", "start_time": 0, "end_time": 6},
        {"observation_id": "b", "video_id": "v", "start_time": 6, "end_time": 12},
        {"observation_id": "c", "video_id": "v", "start_time": 20, "end_time": 26},
    ]
    episodes = group_contiguous_records(rows)
    assert [len(item["members"]) for item in episodes] == [2, 1]

