"""High-level A+C service interface over M0, M1, M2, and M3-Focus causal readout."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

from .strategies import (
    EvidenceSelection,
    select_m0,
    select_m1,
    select_m2_causal,
    select_m2_egorag,
    select_m3_focus,
)
from .video import VideoTimeline

MemoryMode = Literal[
    "M0", "M1", "M2", "M2+", "M2-text", "M2-causal", "M2-hybrid", "M2-rerank",
    "M3-Focus", "M3-Focus-no-bg", "M3-Focus-no-tail",
]


@dataclass
class ACPrediction:
    answer: str
    mode: str
    evidence_ids: list[str] = field(default_factory=list)
    timestamps: list[float] = field(default_factory=list)
    reason: str = ""
    latency_ms: int = 0
    trace: dict[str, Any] = field(default_factory=dict)


class ACService:
    """Unified A+C retrieval and QA service respecting query-time causality."""

    def __init__(
        self,
        video_id: str,
        timeline: VideoTimeline,
        egorag: Any | None = None,
        answerer: Any | None = None,
        m1_frames: int = 64,
        query_date: str = "DAY1",
    ) -> None:
        self.video_id = video_id
        self.timeline = timeline
        self.egorag = egorag
        self.answerer = answerer
        self.m1_frames = m1_frames
        self.query_date = query_date

    def select_evidence(
        self,
        query_time: float,
        question: str,
        mode: MemoryMode | str = "M1",
    ) -> EvidenceSelection:
        if mode == "M0":
            return select_m0(self.timeline, query_time)
        if mode == "M1":
            return select_m1(self.timeline, query_time, num_frames=self.m1_frames)
        if mode in ("M2", "M2+", "M2-text"):
            if self.egorag is None:
                raise ValueError(f"Mode {mode} requires a HierarchicalEgoRAG instance")
            bundle = self.egorag.retrieve(
                query=question,
                video_id=self.video_id,
                query_date=self.query_date,
                query_time=query_time,
                use_structured=(mode in ("M2+", "M2-text")),
            )
            frames_per_clip = 0 if mode == "M2-text" else 3
            return select_m2_egorag(bundle, self.timeline, query_time, frames_per_clip=frames_per_clip)
        if mode in ("M2-causal", "M2-hybrid", "M2-rerank"):
            if self.egorag is None:
                raise ValueError(f"Mode {mode} requires a HierarchicalEgoRAG instance")
            bundle = self.egorag.retrieve(
                query=question,
                video_id=self.video_id,
                query_date=self.query_date,
                query_time=query_time,
                use_structured=False,
            )
            return select_m2_causal(bundle, self.timeline, query_time)
        if mode in ("M3-Focus", "M3-Focus-no-bg", "M3-Focus-no-tail"):
            if self.egorag is None:
                raise ValueError(f"Mode {mode} requires a HierarchicalEgoRAG instance")
            bundle = self.egorag.retrieve(
                query=question,
                video_id=self.video_id,
                query_date=self.query_date,
                query_time=query_time,
                use_structured=False,
            )
            return select_m3_focus(
                bundle,
                self.timeline,
                query_time,
                bg_frames=0 if mode == "M3-Focus-no-bg" else 6,
                clip_frames=5,
                tail_seconds=0.0 if mode == "M3-Focus-no-tail" else 35.0,
                tail_frames=0 if mode == "M3-Focus-no-tail" else 7,
                max_budget=28,
            )
        raise ValueError(f"Unsupported memory mode: {mode!r}")

    def answer(
        self,
        item: dict[str, Any],
        mode: MemoryMode | str = "M1",
    ) -> ACPrediction:
        if self.answerer is None:
            raise ValueError("ACService.answer requires an answerer")
        query_time = float(item["query_time"])
        question = str(item["question"])
        selection = self.select_evidence(query_time, question, mode=mode)
        result = self.answerer.answer(item, selection, self.timeline)
        return ACPrediction(
            answer=result.answer,
            mode=str(mode),
            evidence_ids=list(result.evidence_ids),
            timestamps=list(selection.point_timestamps),
            reason=result.reason,
            latency_ms=int(result.latency_ms),
            trace=dict(selection.trace),
        )
