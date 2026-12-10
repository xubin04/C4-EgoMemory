from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from egomemory.retrieval import BM25Retriever
from egomemory.srt_memory import Observation
from egomemory.time_utils import format_clock, parse_clock


def test_clock_round_trip():
    seconds = parse_clock("11244408")
    assert format_clock(seconds) == "11:24:44.08"


def test_retrieval_filters_future_observations():
    observations = [
        Observation("past", "v", 10, 16, "银色钥匙放进背包", ["test"]),
        Observation("future", "v", 22, 28, "银色钥匙放进抽屉", ["test"]),
    ]
    hits = BM25Retriever(observations).search("钥匙在哪里", query_time=20, video_id="v")
    assert [hit.observation.observation_id for hit in hits] == ["past"]


def test_retrieval_respects_video_id():
    observations = [
        Observation("a", "v1", 10, 16, "black marker table", ["test"]),
        Observation("b", "v2", 10, 16, "black marker room", ["test"]),
    ]
    hits = BM25Retriever(observations).search(
        "black marker", query_time=20, video_id="v1"
    )
    assert [hit.observation.observation_id for hit in hits] == ["a"]

