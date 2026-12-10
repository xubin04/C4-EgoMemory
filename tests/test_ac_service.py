from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from egomemory.ac_service import ACService
from egomemory.egorag import HierarchicalEgoRAG
from egomemory.memory_bank import ClipMemory, HierarchicalMemoryBank, TemporalSummary
from egomemory.retrieval import BM25Retriever
from egomemory.srt_memory import Observation


class FakeTimeline:
    start = 0.0
    end = 100.0

    def sample_uniform(self, query_time, count):
        return [query_time * index / (count - 1) for index in range(count)]


def test_ac_service_all_modes_never_use_future_evidence():
    observations = [
        Observation("past", "v", 10, 16, "phone placed on table"),
        Observation("future", "v", 40, 46, "phone moved to bag"),
    ]
    service = ACService("v", FakeTimeline(), BM25Retriever(observations), m1_frames=4)
    for mode in ("M0", "M1", "M2"):
        result = service.answer("q", "v", 30, "where is phone", mode)
        assert result.status == "evidence_only"
        assert all("00:00:4" not in evidence for evidence in result.evidence)


def test_ac_service_accepts_shared_responder():
    service = ACService("v", FakeTimeline())
    result = service.answer(
        "q", "v", 30, "what is visible", "M0", responder=lambda question, evidence: "table"
    )
    assert result.answer == "table"
    assert result.status == "ok"


def test_ac_service_routes_m2_to_hierarchical_egorag():
    clip = ClipMemory(
        clip_id="c1",
        video_id="v",
        date="DAY1",
        hour=0,
        start_time=10,
        end_time=20,
        video_path="c1.mp4",
        representative_frame_timestamps=[15],
        evidence_frames=[{"frame_id": "f0", "timestamp": 15}],
        visual_caption="phone on table",
        transcript="original phone transcript",
    )
    hour = TemporalSummary("h1", "hour", "v", "DAY1", 10, 20, "phone", 0, ["c1"])
    day = TemporalSummary("d1", "day", "v", "DAY1", 10, 20, "phone", None, ["h1"])
    egorag = HierarchicalEgoRAG(HierarchicalMemoryBank([clip], [hour], [day]))
    service = ACService("v", FakeTimeline(), hierarchical_retriever=egorag)
    result = service.answer("q", "v", 30, "where is phone", "M2", query_date="DAY1")
    assert result.evidence_bundle is not None
    assert result.evidence_bundle["clips"][0]["clip_id"] == "c1"

