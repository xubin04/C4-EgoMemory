import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from egomemory.qaego4d import evidence_window_hit, expand_retrieval_query, load_groundvqa_split
from egomemory.strategies import EvidenceSelection
from egomemory.srt_memory import parse_relative_srt


def write_fixture(tmp_path: Path, *, answer: str = "table") -> Path:
    video_dir = tmp_path / "videos"
    video_dir.mkdir()
    (video_dir / "dev_1.mp4").touch()
    path = tmp_path / "groundvqa.json"
    path.write_text(
        json.dumps(
            [
                {
                    "video_id": "v1",
                    "video_path": "videos/dev_1.mp4",
                    "duration": 120,
                    "conversations": [
                        {
                            "question": "Where was the cup?",
                            "choices": ["floor", "table", "sink", "shelf"],
                            "answer": answer,
                            "temporal_windows": [[30, 35]],
                        }
                    ],
                }
            ]
        ),
        encoding="utf-8",
    )
    return path


def test_loader_separates_public_query_from_ground_truth(tmp_path):
    videos = load_groundvqa_split(write_fixture(tmp_path), split="dev")
    sample = videos[0].samples[0]
    item = sample.public.answerer_item()
    assert sample.public.query_time == 120
    assert sample.public.retrieval_query == "Where was the cup?"
    assert sample.ground_truth.answer_letter == "B"
    assert "answer" not in item
    assert "temporal_windows" not in item
    assert item["choice_b"] == "table"


def test_public_query_expansion_adds_caption_synonyms_without_choices():
    expanded = expand_retrieval_query("Where was the spanner before I carried it?")
    assert "wrench" in expanded
    assert "moved" in expanded
    assert "shelf" not in expanded


def test_loader_rejects_answer_not_in_choices(tmp_path):
    path = write_fixture(tmp_path, answer="drawer")
    try:
        load_groundvqa_split(path)
    except ValueError as error:
        assert "must match exactly one choice" in str(error)
    else:
        raise AssertionError("invalid answer was accepted")


def test_evidence_recall_uses_interval_overlap_not_single_target_point():
    selection = EvidenceSelection(strategy="M2", interval_timestamps=[(20, 32)])
    assert evidence_window_hit(selection, [(30, 35)])
    assert not evidence_window_hit(selection, [(40, 45)])


def test_parse_relative_srt(tmp_path: Path):
    path = tmp_path / "dev_1.srt"
    path.write_text(
        "1\n00:00:01,500 --> 00:00:03,000\nhello world\n",
        encoding="utf-8",
    )
    cues = parse_relative_srt(path)
    assert [(cue.start, cue.end, cue.text) for cue in cues] == [
        (1.5, 3.0, "hello world")
    ]
