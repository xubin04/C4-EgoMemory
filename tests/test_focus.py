from pathlib import Path
from types import SimpleNamespace
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from egomemory.ac_service import ACService
from egomemory.egorag import EvidenceBundle
from egomemory.focus import visual_readout
from egomemory.strategies import EvidenceSelection
from egomemory.video_reader import VideoTimeline


def timeline(*bounds):
    t = object.__new__(VideoTimeline)
    t.clips = [SimpleNamespace(start=a, end=b) for a, b in bounds]
    return t


def retrieve(source="v", prior=((20, 50),)):
    def selection(video_id, t, question):
        clip = SimpleNamespace(video_id=source, date="DAY1", start_time=100,
                               end_time=130, evidence_frames=[])
        bundle = EvidenceBundle("M2-Official", video_id, "DAY1", t, [clip],
                                [], [], 0, {"initial_spans": prior})
        return EvidenceSelection("M2-Official", interval_timestamps=[(100, 130)],
                                 evidence_bundle=bundle)
    return selection


def test_budget_short_path_does_not_call_retriever():
    tl = timeline((200, 480))
    service = ACService("v", tl, official_retriever=lambda *_: pytest.fail("unexpected"))
    for mode in ["M2-Budget", "M2-Dual", "M2-Focus"]:
        assert service.select_evidence(290, "why?", mode) == service.select_evidence(290, "why?", "M1")


def test_dual_protects_dropped_initial_candidates_without_scoring_unsampled_intervals():
    svc = ACService("v", timeline((0, 240)), official_retriever=retrieve())
    plain = svc.select_evidence(200, "What?", "M2-Frames")
    dual = svc.select_evidence(200, "What?", "M2-Dual")
    assert min(plain.point_timestamps) >= 100
    assert dual.point_timestamps == sorted(set(dual.point_timestamps))
    assert len(dual.point_timestamps) <= 64 and max(dual.point_timestamps) <= 200
    assert any(20 <= t < 50 for t in dual.point_timestamps)
    assert any(94 < t < 100 for t in dual.point_timestamps)
    assert dual.source_bundle is not None
    frames = dual.source_bundle.trace["visual_frames"]
    assert frames[0]["frame_id"] == "frame_000"
    assert [f["timestamp"] for f in frames] == dual.point_timestamps
    assert dual.evidence_bundle is None and not dual.interval_timestamps
    assert svc.select_evidence(200, "What?", "M2-Budget").evidence_bundle is not None


def test_count_gets_more_recent_frames():
    tl = timeline((0, 400))
    def count_recent(q):
        result = visual_readout(tl, 240, q, [(0, 30)], focus=True)
        return sum(180 < t < 240 for t in result.point_timestamps)
    assert count_recent("How many actions?") > count_recent("Which action?")


def test_no_gap_padding_and_no_future_frames():
    tl = timeline((100, 165), (200, 300))
    for focus in (False, True):
        sel = visual_readout(tl, 280, "Where?", [(135, 165), (250, 280)], focus=focus)
        assert all(100 <= t < 165 or 200 <= t <= 280 for t in sel.point_timestamps)
    for bad in [[(160, 220)], [(230, 281)], [(200, 200)], [(210, float("nan"))],
                [(200, 210)] * 4]:
        with pytest.raises(ValueError):
            visual_readout(tl, 280, "?", [(130, 160)], focus=True, initial=bad)


def test_service_rejects_mismatched_sources_dates_and_initial_spans():
    for retriever in [retrieve("other"), retrieve(prior=[(180, 201)]), retrieve(prior=[])]:
        svc = ACService("v", timeline((0, 240)), official_retriever=retriever)
        with pytest.raises(ValueError):
            svc.select_evidence(200, "?", "M2-Dual")
        with pytest.raises(ValueError):
            svc.select_evidence(200, "?", "M2-Focus", query_date="DAY2")


def test_control_never_silently_substitutes_history():
    tl = timeline((0, 240))
    with pytest.raises(ValueError):
        visual_readout(tl, 200, "?", [], focus=False)
    assert visual_readout(tl, 200, "?", [], focus=True).point_timestamps == tl.sample_uniform(200, 64)
