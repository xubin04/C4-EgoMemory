from __future__ import annotations

from dataclasses import dataclass, replace
import time
from typing import Callable, Literal

from .focus import fits_three_clips, visual_readout
from .egorag import HierarchicalEgoRAG
from .retrieval import BM25Retriever
from .strategies import (
    EvidenceSelection,
    select_m0,
    select_m1,
    select_m2,
    select_m2_egorag,
)
from .time_utils import format_clock
from .video_reader import VideoTimeline


MemoryMode = Literal["M0", "M1", "M2", "M2+", "M2-Official", "M2-Frames", "M2-Focus", "M2-Dual", "M2-Budget"]


@dataclass(frozen=True)
class ACPrediction:
    question_id: str
    video_id: str
    query_time: float
    memory_mode: str
    answer: str | None
    evidence: list[str]
    latency_ms: int
    status: str
    evidence_bundle: dict | None = None


class ACService:
    """Unified A+C entry point with strict no-future evidence selection."""

    def __init__(
        self,
        video_id: str,
        timeline: VideoTimeline,
        retriever: BM25Retriever | None = None,
        hierarchical_retriever: HierarchicalEgoRAG | None = None,
        m1_frames: int = 64,
        m2_top_k: int = 3,
        official_retriever: Callable[[str, float, str], EvidenceSelection] | None = None,
    ):
        self.video_id = video_id
        self.timeline = timeline
        self.retriever = retriever
        self.hierarchical_retriever = hierarchical_retriever
        self.m1_frames = m1_frames
        self.m2_top_k = m2_top_k
        self.official_retriever = official_retriever

    def select_evidence(
        self,
        query_time: float,
        question: str,
        memory_mode: MemoryMode,
        query_date: str | None = None,
    ) -> EvidenceSelection:
        if memory_mode == "M0":
            selection = select_m0(query_time)
        elif memory_mode == "M1":
            selection = select_m1(self.timeline, query_time, self.m1_frames)
        elif memory_mode == "M2":
            if self.hierarchical_retriever is not None:
                selection = select_m2_egorag(
                    self.hierarchical_retriever,
                    question,
                    query_time,
                    self.video_id,
                    query_date=query_date,
                )
            elif self.retriever is None:
                raise RuntimeError("M2 requires an upstream timestamped-memory retriever")
            else:
                # Compatibility fallback for old experiments and flat-retrieval ablations.
                selection = select_m2(
                    self.retriever,
                    question,
                    query_time,
                    self.video_id,
                    self.m2_top_k,
                )
        elif memory_mode in ("M2-Frames", "M2-Focus", "M2-Dual", "M2-Budget"):
            if query_date not in (None, "DAY1"):
                raise ValueError("Visual readout requires a single DAY1 timeline")
            if memory_mode != "M2-Frames" and fits_three_clips(self.timeline, query_time):
                return self.select_evidence(query_time, question, "M1")
            if self.official_retriever is None and self.hierarchical_retriever is None:
                raise RuntimeError("Visual readout requires timestamped clip memory")
            base = self.select_evidence(
                query_time, question,
                "M2-Official" if self.official_retriever else "M2", "DAY1"
            )
            bundle = base.evidence_bundle
            if bundle is None or any(c.date != "DAY1" or c.video_id != self.video_id
                                     for c in bundle.clips):
                raise ValueError("Expected same-source DAY1 clips")
            if memory_mode == "M2-Budget":
                return base
            prior = bundle.trace.get("initial_spans") if memory_mode == "M2-Dual" else []
            if memory_mode == "M2-Dual" and not prior:
                raise ValueError("M2-Dual requires initial candidates from official reranking")
            selection = visual_readout(
                self.timeline, query_time, question,
                [(c.start_time, c.end_time) for c in bundle.clips],
                focus=memory_mode != "M2-Frames", budget=self.m1_frames, initial=prior
            )
            selection.source_bundle = replace(
                bundle, trace={**bundle.trace, "readout": selection.strategy,
                               "visual_frames": [
                                   {"frame_id": f"frame_{i:03d}", "timestamp": t}
                                   for i, t in enumerate(selection.point_timestamps)
                               ]},
            )
        elif memory_mode == "M2-Official":
            if self.official_retriever is None or query_date not in (None, "DAY1"):
                raise RuntimeError("M2-Official requires a bound GroundVQA DAY1 retriever")
            selection = self.official_retriever(self.video_id, query_time, question)
            bundle = selection.evidence_bundle
            if (bundle is None or bundle.video_id != self.video_id or bundle.query_time != query_time
                    or bundle.query_date != "DAY1" or len(bundle.clips) > 3
                    or any(b > query_time for _, b in selection.interval_timestamps)):
                raise ValueError("Invalid official evidence bundle")
            for clip in bundle.clips:
                if (clip.video_id != self.video_id or clip.date != "DAY1"
                        or not 0 <= clip.start_time < clip.end_time <= query_time
                        or any(not clip.start_time <= f["timestamp"] <= clip.end_time for f in clip.evidence_frames)):
                    raise ValueError("Out-of-scope official evidence")
        elif memory_mode == "M2+":
            if self.hierarchical_retriever is None:
                raise RuntimeError("M2+ requires a hierarchical EgoRAG retriever")
            selection = select_m2_egorag(
                self.hierarchical_retriever,
                question,
                query_time,
                self.video_id,
                query_date=query_date,
                event_aware=True,
            )
        else:
            raise ValueError(f"Unsupported memory mode: {memory_mode}")
        if any(value > query_time + 1e-6 for value in selection.point_timestamps):
            raise AssertionError("Future point evidence selected")
        if selection.evidence_bundle is None and any(
            end > query_time + 1e-6 for _, end in selection.interval_timestamps
        ):
            raise AssertionError("Future interval evidence selected")
        return selection

    def answer(
        self,
        question_id: str,
        video_id: str,
        query_time: float,
        question: str,
        memory_mode: MemoryMode,
        responder: Callable[[str, EvidenceSelection], str] | None = None,
        query_date: str | None = None,
    ) -> ACPrediction:
        if video_id != self.video_id:
            raise ValueError(f"Unknown video_id {video_id!r}; expected {self.video_id!r}")
        started = time.perf_counter()
        selection = self.select_evidence(
            query_time, question, memory_mode, query_date=query_date
        )
        answer = responder(question, selection) if responder is not None else None
        evidence = [format_clock(value) for value in selection.point_timestamps]
        evidence.extend(
            f"{format_clock(start)}--{format_clock(end)}"
            for start, end in selection.interval_timestamps
        )
        return ACPrediction(
            question_id=question_id,
            video_id=video_id,
            query_time=query_time,
            memory_mode=memory_mode,
            answer=answer,
            evidence=evidence,
            latency_ms=round((time.perf_counter() - started) * 1000),
            status="ok" if responder is not None else "evidence_only",
            evidence_bundle=(
                (selection.evidence_bundle or selection.source_bundle).to_dict()
                if selection.evidence_bundle or selection.source_bundle
                else None
            ),
        )

