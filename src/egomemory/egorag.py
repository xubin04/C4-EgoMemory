from __future__ import annotations

from dataclasses import asdict, dataclass, field
import re
import time
from typing import Any, Iterable, Sequence, TypeVar

from .memory_bank import (
    ClipMemory,
    HierarchicalMemoryBank,
    TemporalSummary,
    day_number,
    is_complete_before,
)
from .retrieval import BM25Retriever
from .semantic_retrieval import SemanticEmbeddingClient
from .srt_memory import Observation
from .time_utils import format_clock


T = TypeVar("T")


def _queries(value: str | Sequence[str]) -> list[str]:
    values = [value] if isinstance(value, str) else list(value)
    return list(dict.fromkeys(item.strip() for item in values if item.strip()))


def _atomic_texts(text: str) -> list[str]:
    """Split a caption into event-sized units like the official Chroma index."""
    values = [item.strip() for item in re.split(r"(?<=[.!?])\s+|\n+", text) if item.strip()]
    return values or ([text.strip()] if text.strip() else [])


@dataclass(frozen=True)
class SummaryHit:
    summary_id: str
    level: str
    date: str
    hour: int | None
    start_time: float
    end_time: float
    score: float
    rank: int
    partial: bool = False


@dataclass(frozen=True)
class ClipHit:
    clip: ClipMemory
    score: float
    rank: int
    event_group: str | None = None


@dataclass(frozen=True)
class EvidenceClip:
    clip_id: str
    video_id: str
    date: str
    start_time: float
    end_time: float
    video_path: str
    score: float
    visual_caption: str
    transcript: str
    structured_memory: str
    evidence_frames: list[dict[str, Any]]
    source_observation_ids: list[str]
    object_ids: list[str]
    event_ids: list[str]
    state_changes: list[dict[str, Any]]

    @classmethod
    def from_hit(cls, hit: ClipHit) -> "EvidenceClip":
        clip = hit.clip
        return cls(
            clip_id=clip.clip_id,
            video_id=clip.video_id,
            date=clip.date,
            start_time=clip.start_time,
            end_time=clip.end_time,
            video_path=clip.video_path,
            score=hit.score,
            visual_caption=clip.visual_caption,
            transcript=clip.transcript,
            structured_memory=clip.structured_memory,
            evidence_frames=clip.evidence_frames,
            source_observation_ids=clip.source_observation_ids,
            object_ids=clip.object_ids,
            event_ids=clip.event_ids,
            state_changes=clip.state_changes,
        )


@dataclass(frozen=True)
class EvidenceBundle:
    strategy: str
    video_id: str
    query_date: str
    query_time: float
    clips: list[EvidenceClip]
    day_hits: list[SummaryHit]
    hour_hits: list[SummaryHit]
    retrieval_latency_ms: int
    trace: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_prompt_text(self) -> str:
        blocks = []
        for clip in self.clips:
            blocks.append(
                "\n".join(
                    [
                        f"[{clip.clip_id}] {clip.date} "
                        f"{format_clock(clip.start_time)}-{format_clock(clip.end_time)}",
                        f"visual_caption: {clip.visual_caption}",
                        f"original_transcript: {clip.transcript}",
                        f"structured_memory: {clip.structured_memory}",
                        "evidence_frames: "
                        + ", ".join(
                            f"{item.get('frame_id')}@{format_clock(float(item['timestamp']))}"
                            for item in clip.evidence_frames
                            if item.get("timestamp") is not None
                        ),
                    ]
                )
            )
        return "\n\n".join(blocks)


@dataclass(frozen=True)
class EgoRAGResult:
    clip_hits: list[ClipHit]
    bundle: EvidenceBundle


def _rank_items(
    query: str | Sequence[str],
    items: Sequence[T],
    id_fn,
    text_fn,
    start_fn,
    end_fn,
    top_k: int,
    semantic_client: SemanticEmbeddingClient | None = None,
) -> list[tuple[T, float]]:
    if not items:
        return []
    observations = [
        Observation(
            observation_id=str(id_fn(item)),
            video_id="candidate",
            start_time=float(start_fn(item)),
            end_time=float(end_fn(item)),
            text=str(text_fn(item)),
        )
        for item in items
    ]
    scores = {str(id_fn(item)): 0.0 for item in items}
    for query_text in _queries(query):
        hits = BM25Retriever(observations).search(
            query_text,
            query_time=float("inf"),
            top_k=max(top_k, len(items)),
            video_id="candidate",
        )
        peak = max((hit.score for hit in hits), default=0.0)
        for hit in hits:
            if peak:
                key = hit.observation.observation_id
                scores[key] = max(scores[key], hit.score / peak)
        if semantic_client is not None:
            similarities = semantic_client.similarities(
                query_text, [str(text_fn(item)) for item in items]
            )
            low = min(similarities, default=0.0)
            high = max(similarities, default=0.0)
            for item, similarity in zip(items, similarities):
                semantic = (similarity - low) / (high - low) if high > low else 0.0
                key = str(id_fn(item))
                scores[key] = max(scores[key], 0.4 * scores[key] + 0.6 * semantic)
    by_id = {str(id_fn(item)): item for item in items}
    ranked = sorted(
        ((by_id[key], score) for key, score in scores.items()),
        key=lambda pair: (pair[1], end_fn(pair[0])),
        reverse=True,
    )
    seen = {str(id_fn(item)) for item, _ in ranked}
    # Lexical BM25 can have all-zero overlap. Fill deterministically by recency so
    # the paper's fixed Top-K contract remains explicit instead of silently shrinking.
    for item in sorted(items, key=lambda value: (end_fn(value), id_fn(value)), reverse=True):
        if str(id_fn(item)) not in seen:
            ranked.append((item, 0.0))
            seen.add(str(id_fn(item)))
    return ranked[:top_k]


def rank_clip_memories(
    query: str | Sequence[str],
    clips: Sequence[ClipMemory],
    top_k: int,
    semantic_client: SemanticEmbeddingClient | None = None,
) -> list[tuple[ClipMemory, float]]:
    """Sentence-level BM25 + semantic fusion inside the EgoRAG clip stage."""
    if not clips:
        return []
    fields = (
        lambda clip: clip.visual_caption,
        lambda clip: clip.transcript,
        lambda clip: clip.structured_memory,
    )
    normalized_scores: dict[str, list[float]] = {clip.clip_id: [] for clip in clips}
    by_id = {clip.clip_id: clip for clip in clips}
    query_values = _queries(query)
    for text_fn in fields:
        sentence_rows = []
        for clip in clips:
            for sentence_index, sentence in enumerate(_atomic_texts(text_fn(clip))):
                sentence_rows.append((clip.clip_id, sentence_index, sentence))
        field_scores = {clip.clip_id: 0.0 for clip in clips}
        if sentence_rows:
            observations = [
                Observation(
                    f"{clip_id}::{sentence_index}",
                    "candidate",
                    by_id[clip_id].start_time,
                    by_id[clip_id].end_time,
                    sentence,
                )
                for clip_id, sentence_index, sentence in sentence_rows
            ]
            for query_text in query_values:
                hits = BM25Retriever(observations).search(
                    query_text,
                    query_time=float("inf"),
                    top_k=len(observations),
                    video_id="candidate",
                )
                peak = max((hit.score for hit in hits), default=0.0)
                if peak:
                    for hit in hits:
                        clip_id = hit.observation.observation_id.split("::", 1)[0]
                        field_scores[clip_id] = max(field_scores[clip_id], hit.score / peak)
                if semantic_client is not None:
                    similarities = semantic_client.similarities(
                        query_text, [sentence for _, _, sentence in sentence_rows]
                    )
                    low = min(similarities, default=0.0)
                    high = max(similarities, default=0.0)
                    for (clip_id, _, _), similarity in zip(sentence_rows, similarities):
                        semantic = (similarity - low) / (high - low) if high > low else 0.0
                        combined = 0.4 * field_scores[clip_id] + 0.6 * semantic
                        field_scores[clip_id] = max(field_scores[clip_id], combined)
        for clip in clips:
            normalized_scores[clip.clip_id].append(field_scores[clip.clip_id])
    combined = []
    for clip_id, values in normalized_scores.items():
        # Max protects a rare transcript/entity match from generic visual-caption
        # length; the small mean term rewards agreement across modalities.
        score = max(values) + 0.15 * sum(values) / len(values)
        combined.append((by_id[clip_id], score))
    combined.sort(key=lambda item: (item[1], item[0].end_time), reverse=True)
    return combined[:top_k]


class HierarchicalEgoRAG:
    """Paper-style day -> hour -> Top-3 30-second clip retrieval.

    The retained BM25 scorer is fused with optional cached semantic embeddings,
    matching the official release's sentence-level semantic retrieval role while
    preserving the project's dependency-free lexical baseline.
    """

    def __init__(
        self,
        memory: HierarchicalMemoryBank,
        top_days: int = 1,
        top_hours: int = 2,
        top_clips: int = 3,
        semantic_client: SemanticEmbeddingClient | None = None,
    ):
        if min(top_days, top_hours, top_clips) < 1:
            raise ValueError("all Top-K values must be positive")
        self.memory = memory
        self.top_days = top_days
        self.top_hours = top_hours
        self.top_clips = top_clips
        self.semantic_client = semantic_client

    def _safe_hours(
        self, video_id: str, query_date: str, query_time: float
    ) -> list[tuple[TemporalSummary, bool]]:
        eligible_clips = self.memory.eligible_clips(video_id, query_date, query_time)
        by_bucket: dict[tuple[str, int], list[ClipMemory]] = {}
        for clip in eligible_clips:
            by_bucket.setdefault((clip.date, clip.hour), []).append(clip)
        loaded = {
            (item.date, item.hour): item
            for item in self.memory.hour_summaries
            if item.video_id == video_id
            and item.hour is not None
            and is_complete_before(item.date, item.end_time, query_date, query_time)
        }
        output: list[tuple[TemporalSummary, bool]] = []
        for (date, hour), clips in sorted(
            by_bucket.items(), key=lambda pair: (day_number(pair[0][0]), pair[0][1])
        ):
            clips.sort(key=lambda item: item.start_time)
            loaded_item = loaded.get((date, hour))
            if loaded_item is not None and loaded_item.end_time >= clips[-1].end_time - 1e-6:
                output.append((loaded_item, False))
                continue
            synthetic = TemporalSummary(
                summary_id=f"{video_id}_{date}_h{hour:02d}_partial",
                level="hour",
                video_id=video_id,
                date=date,
                hour=hour,
                start_time=clips[0].start_time,
                end_time=clips[-1].end_time,
                summary="\n".join(clip.retrieval_text for clip in clips),
                child_ids=[clip.clip_id for clip in clips],
                raw={"query_safe_partial": True},
            )
            output.append((synthetic, True))
        return output

    def _safe_days(
        self,
        video_id: str,
        query_date: str,
        query_time: float,
        safe_hours: list[tuple[TemporalSummary, bool]],
    ) -> list[tuple[TemporalSummary, bool]]:
        by_date: dict[str, list[TemporalSummary]] = {}
        for item, _ in safe_hours:
            by_date.setdefault(item.date, []).append(item)
        loaded = {
            item.date: item
            for item in self.memory.day_summaries
            if item.video_id == video_id
            and is_complete_before(item.date, item.end_time, query_date, query_time)
        }
        output = []
        for date, hours in sorted(by_date.items(), key=lambda pair: day_number(pair[0])):
            hours.sort(key=lambda item: item.start_time)
            loaded_item = loaded.get(date)
            if loaded_item is not None and loaded_item.end_time >= hours[-1].end_time - 1e-6:
                output.append((loaded_item, False))
                continue
            output.append(
                (
                    TemporalSummary(
                        summary_id=f"{video_id}_{date}_day_partial",
                        level="day",
                        video_id=video_id,
                        date=date,
                        hour=None,
                        start_time=hours[0].start_time,
                        end_time=hours[-1].end_time,
                        summary="\n".join(item.summary for item in hours),
                        child_ids=[item.summary_id for item in hours],
                        raw={"query_safe_partial": True},
                    ),
                    True,
                )
            )
        return output

    def _summary_hits(
        self,
        query: str | Sequence[str],
        candidates: list[tuple[TemporalSummary, bool]],
        top_k: int,
    ) -> list[SummaryHit]:
        partial_by_id = {item.summary_id: partial for item, partial in candidates}
        ranked = _rank_items(
            query,
            [item for item, _ in candidates],
            lambda item: item.summary_id,
            lambda item: item.retrieval_text,
            lambda item: item.start_time,
            lambda item: item.end_time,
            top_k,
            semantic_client=self.semantic_client,
        )
        return [
            SummaryHit(
                summary_id=item.summary_id,
                level=item.level,
                date=item.date,
                hour=item.hour,
                start_time=item.start_time,
                end_time=item.end_time,
                score=score,
                rank=rank,
                partial=partial_by_id[item.summary_id],
            )
            for rank, (item, score) in enumerate(ranked, start=1)
        ]

    @staticmethod
    def _event_aware_select(hits: list[ClipHit], top_k: int, question: str) -> list[ClipHit]:
        normalized = question.lower()
        wants_last = bool(re.search(r"\b(last|latest|most recent)\b|最后|最近|上一次", normalized))
        wants_first = bool(re.search(r"\b(first|earliest)\b|最先|第一次|最早", normalized))
        positive = [hit for hit in hits if hit.score > 0] or hits
        peak = max((hit.score for hit in positive), default=0.0)
        # Temporal ordering is applied only inside a semantically plausible band.
        # Sorting every lexical match by time promotes unrelated early/late clips.
        temporal_candidates = (
            [hit for hit in positive if hit.score >= peak * 0.60]
            if peak > 0
            else positive
        )
        if wants_last:
            ordered = sorted(
                temporal_candidates,
                key=lambda hit: (hit.clip.end_time, hit.score),
                reverse=True,
            )
        elif wants_first:
            ordered = sorted(
                temporal_candidates, key=lambda hit: (hit.clip.start_time, -hit.score)
            )
        elif not any(hit.clip.event_ids or hit.clip.object_ids for hit in positive):
            # GroundVQA has no B-provided event IDs.  M2+ therefore uses a
            # conservative temporal-diversity fallback inside the top lexical
            # pool so three near-duplicate observations do not consume Top-3.
            # The paper-style M2 path above remains unchanged.
            remaining = list(positive)
            selected: list[ClipHit] = []
            span_start = min(hit.clip.start_time for hit in remaining)
            span_end = max(hit.clip.end_time for hit in remaining)
            span = max(span_end - span_start, 1.0)
            while remaining and len(selected) < top_k:
                if not selected:
                    chosen = max(remaining, key=lambda hit: (hit.score, hit.clip.end_time))
                else:
                    def diversified_score(hit: ClipHit) -> tuple[float, float]:
                        midpoint = (hit.clip.start_time + hit.clip.end_time) / 2
                        distance = min(
                            abs(midpoint - (item.clip.start_time + item.clip.end_time) / 2)
                            for item in selected
                        ) / span
                        semantic = hit.score / peak if peak > 0 else 0.0
                        return 0.75 * semantic + 0.25 * distance, hit.score

                    chosen = max(remaining, key=diversified_score)
                selected.append(chosen)
                remaining.remove(chosen)
            ordered = selected
        else:
            ordered = sorted(
                positive,
                key=lambda hit: (hit.score + (0.05 if hit.clip.state_changes else 0.0), hit.clip.end_time),
                reverse=True,
            )
        output: list[ClipHit] = []
        seen_groups: set[str] = set()
        for hit in ordered:
            group = (
                hit.clip.event_ids[0]
                if hit.clip.event_ids
                else (hit.clip.object_ids[0] if hit.clip.object_ids else hit.clip.clip_id)
            )
            if group in seen_groups:
                continue
            seen_groups.add(group)
            output.append(
                ClipHit(hit.clip, hit.score, len(output) + 1, event_group=group)
            )
            if len(output) == top_k:
                break
        if len(output) < top_k:
            for hit in hits:
                if any(item.clip.clip_id == hit.clip.clip_id for item in output):
                    continue
                output.append(ClipHit(hit.clip, hit.score, len(output) + 1))
                if len(output) == top_k:
                    break
        return output

    def retrieve(
        self,
        question: str | Sequence[str],
        query_time: float,
        video_id: str,
        query_date: str | None = None,
        event_aware: bool = False,
    ) -> EgoRAGResult:
        started = time.perf_counter()
        query_date = query_date or self.memory.infer_query_date(video_id)
        safe_hours = self._safe_hours(video_id, query_date, query_time)
        safe_days = self._safe_days(video_id, query_date, query_time, safe_hours)
        day_hits = self._summary_hits(question, safe_days, self.top_days)
        selected_dates = {hit.date for hit in day_hits}
        hour_candidates = [item for item in safe_hours if item[0].date in selected_dates]
        hour_hits = self._summary_hits(question, hour_candidates, self.top_hours)
        selected_hour_ids = {hit.summary_id for hit in hour_hits}
        selected_ranges = [
            (hit.date, hit.start_time, hit.end_time) for hit in hour_hits
        ]
        clips = [
            clip
            for clip in self.memory.eligible_clips(video_id, query_date, query_time)
            if any(
                clip.date == date
                and clip.start_time >= start - 1e-6
                and clip.end_time <= end + 1e-6
                for date, start, end in selected_ranges
            )
        ]
        retrieval_pool_size = max(self.top_clips * 4, 12) if event_aware else self.top_clips
        ranked = rank_clip_memories(
            question, clips, retrieval_pool_size, semantic_client=self.semantic_client
        )
        clip_hits = [
            ClipHit(clip=item, score=score, rank=rank)
            for rank, (item, score) in enumerate(ranked, start=1)
        ]
        if event_aware:
            clip_hits = self._event_aware_select(
                clip_hits, self.top_clips, _queries(question)[0]
            )
        else:
            clip_hits = clip_hits[: self.top_clips]
        if any(
            not is_complete_before(hit.clip.date, hit.clip.end_time, query_date, query_time)
            for hit in clip_hits
        ):
            raise AssertionError("EgoRAG retrieved future evidence")
        latency_ms = round((time.perf_counter() - started) * 1000)
        strategy = f"M2+_event_top{self.top_clips}" if event_aware else f"M2_egorag_top{self.top_clips}"
        bundle = EvidenceBundle(
            strategy=strategy,
            video_id=video_id,
            query_date=query_date,
            query_time=query_time,
            clips=[EvidenceClip.from_hit(hit) for hit in clip_hits],
            day_hits=day_hits,
            hour_hits=hour_hits,
            retrieval_latency_ms=latency_ms,
            trace={
                "retrieval": "day_to_hour_to_clip",
                "text_similarity": (
                    "sentence_bm25_qwen_embedding_fusion"
                    if self.semantic_client is not None
                    else "sentence_bm25"
                ),
                "top_days": self.top_days,
                "top_hours": self.top_hours,
                "top_clips": self.top_clips,
                "selected_hour_ids": sorted(selected_hour_ids),
                "event_aware": event_aware,
                "query_safe_partial_summaries": any(hit.partial for hit in [*day_hits, *hour_hits]),
            },
        )
        return EgoRAGResult(clip_hits=clip_hits, bundle=bundle)

