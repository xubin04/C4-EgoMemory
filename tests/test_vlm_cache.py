from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from egomemory.vlm_client import parse_json_object


def test_parse_json_object_ignores_leading_explanation():
    value = parse_json_object("result follows: {\"objects\": [], \"actions\": []} end")
    assert value["objects"] == []


def test_parse_json_object_uses_first_complete_object():
    value = parse_json_object('{"caption":"first"}\n{"caption":"duplicate"}')
    assert value["caption"] == "first"

