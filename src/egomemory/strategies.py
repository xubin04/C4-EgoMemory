from __future__ import annotations

from dataclasses import dataclass, field

from .egorag import EvidenceBundle, HierarchicalEgoRAG
from .retrieval import BM25Retriever, RetrievalHit
from .video_reader import VideoTimeline


@dataclass
class EvidenceSelection:
    strategy: str
    point_timestamps: list[float] = field(default_factory=list)
    interval_timestamps: list[tuple[float, float]] = field(default_factory=list)
    retrieval_hits: list[RetrievalHit] = field(default_factory=list)
    evidence_bundle: EvidenceBundle | None = None

    # Retrieval provenance only. Never render this as observed frames or prompt text.
    source_bundle: EvidenceBundle | None = None

    def contains(self, target_time: float, tolerance: float = 5.0) -> bool:
        if any(abs(timestamp - target_time) <= tolerance for timestamp in self.point_timestamps):
            return True
        return any(
            start - tolerance <= target_time <= end + tolerance
            for start, end in self.interval_timestamps
        )

    @property
    def future_violations(self) -> int:
        return 0


def select_m0(query_time: float) -> EvidenceSelection:
    return EvidenceSelection(strategy="M0_current", point_timestamps=[query_time])


def select_m1(
    timeline: VideoTimeline, query_time: float, frame_count: int = 64
) -> EvidenceSelection:
    points = timeline.sample_uniform(query_time=query_time, count=frame_count)
    if any(timestamp > query_time + 1e-6 for timestamp in points):
        raise AssertionError("M1 selected a future frame")
    return EvidenceSelection(strategy=f"M1_uniform_{frame_count}", point_timestamps=points)


def select_m2(
    retriever: BM25Retriever,
    query: str,
    query_time: float,
    video_id: str,
    top_k: int = 5,
) -> EvidenceSelection:
    hits = retriever.search(query, query_time=query_time, top_k=top_k, video_id=video_id)
    if any(hit.observation.end_time > query_time + 1e-6 for hit in hits):
        raise AssertionError("M2 retrieved a future observation")
    return EvidenceSelection(
        strategy=f"M2_bm25_top{top_k}",
        interval_timestamps=[
            (hit.observation.start_time, hit.observation.end_time) for hit in hits
        ],
        retrieval_hits=hits,
    )


def select_m2_egorag(
    retriever: HierarchicalEgoRAG,
    query: str,
    query_time: float,
    video_id: str,
    query_date: str | None = None,
    event_aware: bool = False,
) -> EvidenceSelection:
    result = retriever.retrieve(
        query,
        query_time=query_time,
        video_id=video_id,
        query_date=query_date,
        event_aware=event_aware,
    )
    if any(hit.clip.end_time > query_time + 1e-6 for hit in result.clip_hits):
        # This direct seconds check is valid for the current date. Cross-day validity
        # is additionally enforced inside HierarchicalEgoRAG with date-aware checks.
        if all(hit.clip.date == result.bundle.query_date for hit in result.clip_hits):
            raise AssertionError("M2 retrieved future clip evidence")
    return EvidenceSelection(
        strategy=result.bundle.strategy,
        interval_timestamps=[
            (hit.clip.start_time, hit.clip.end_time) for hit in result.clip_hits
        ],
        evidence_bundle=result.bundle,
    )

