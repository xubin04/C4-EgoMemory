"""BM25, semantic embedding, and hierarchical EgoRAG retrieval."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path
import re
from typing import Any, Callable, Sequence

import numpy as np
from openai import OpenAI

from .memory import (
    ClipMemory,
    HierarchicalMemoryBank,
    TemporalSummary,
    readable_evidence,
    structured_memory_text,
)


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]", str(text or "").lower())


@dataclass(frozen=True)
class RetrievalHit:
    index: int
    score: float
    item: Any


class BM25Retriever:
    """Lightweight Okapi BM25 scorer over arbitrary text records."""

    def __init__(self, documents: Sequence[Any], text_fn: Callable[[Any], str] = str, k1: float = 1.5, b: float = 0.75) -> None:
        self.documents = list(documents)
        self.k1 = k1
        self.b = b
        self.tokens = [tokenize(text_fn(doc)) for doc in self.documents]
        self.doc_freqs: Counter[str] = Counter()
        for doc_tokens in self.tokens:
            for tok in set(doc_tokens):
                self.doc_freqs[tok] += 1
        self.avg_len = (sum(len(t) for t in self.tokens) / len(self.tokens)) if self.tokens else 1.0
        self.tfs = [Counter(t) for t in self.tokens]

    def score_one(self, query: str, idx: int) -> float:
        q_tokens = tokenize(query)
        if not q_tokens or not self.documents:
            return 0.0
        n_docs = len(self.documents)
        dl = len(self.tokens[idx]) or 1
        tf_map = self.tfs[idx]
        total = 0.0
        for term in q_tokens:
            tf = tf_map.get(term, 0)
            if tf <= 0:
                continue
            df = self.doc_freqs.get(term, 0)
            idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
            denom = tf + self.k1 * (1.0 - self.b + self.b * dl / self.avg_len)
            total += idf * (tf * (self.k1 + 1.0)) / denom
        return total

    def search(self, query: str | Sequence[str], top_k: int = 5) -> list[RetrievalHit]:
        queries = [query] if isinstance(query, str) else [str(q) for q in query if str(q).strip()]
        if not queries or not self.documents:
            return []
        scored = [
            RetrievalHit(index=i, score=max(self.score_one(q, i) for q in queries), item=doc)
            for i, doc in enumerate(self.documents)
        ]
        scored.sort(key=lambda h: (-h.score, h.index))
        return scored[:top_k]


class SemanticEmbeddingClient:
    """Cached SiliconFlow embedding client for dense semantic retrieval."""

    def __init__(
        self,
        cache_dir: Path | None = None,
        provider: str = "siliconflow",
        model: str = "BAAI/bge-m3",
        client: OpenAI | None = None,
    ) -> None:
        self.cache_dir = Path(cache_dir) if cache_dir else None
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.provider = provider
        self.model = model
        self._client = client

    def _get_client(self) -> OpenAI:
        if self._client is None:
            api_key = os.environ.get("SILICONFLOW_API_KEY", "").strip()
            if not api_key:
                raise RuntimeError("Missing SILICONFLOW_API_KEY for SemanticEmbeddingClient")
            self._client = OpenAI(api_key=api_key, base_url="https://api.siliconflow.cn/v1")
        return self._client

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        items = [str(t or "") for t in texts]
        if not items:
            return np.zeros((0, 0), dtype=np.float32)
        vectors: list[list[float] | None] = [None] * len(items)
        missing_idx: list[int] = []
        missing_texts: list[str] = []

        for idx, text in enumerate(items):
            if self.cache_dir is not None:
                key = hashlib.sha256(f"{self.model}\n{text}".encode("utf-8")).hexdigest()[:24]
                cache_path = self.cache_dir / f"{key}.json"
                if cache_path.exists():
                    vectors[idx] = json.loads(cache_path.read_text(encoding="utf-8"))
                    continue
            missing_idx.append(idx)
            missing_texts.append(text if text.strip() else " ")

        if missing_texts:
            resp = self._get_client().embeddings.create(model=self.model, input=missing_texts)
            for pos, emb_obj in zip(missing_idx, resp.data):
                vec = list(emb_obj.embedding)
                vectors[pos] = vec
                if self.cache_dir is not None:
                    key = hashlib.sha256(f"{self.model}\n{items[pos]}".encode("utf-8")).hexdigest()[:24]
                    (self.cache_dir / f"{key}.json").write_text(json.dumps(vec), encoding="utf-8")

        arr = np.asarray(vectors, dtype=np.float32)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        return arr / norms


@dataclass(frozen=True)
class SummaryHit:
    summary: TemporalSummary
    score: float
    rank: int


@dataclass(frozen=True)
class ClipHit:
    clip: ClipMemory
    score: float
    rank: int


@dataclass(frozen=True)
class EvidenceClip:
    clip_id: str
    video_id: str
    date: str
    start_time: float
    end_time: float
    score: float
    rank: int
    text: str
    structured_text: str = ""
    entities: list[str] = field(default_factory=list)
    events: list[str] = field(default_factory=list)

    @classmethod
    def from_hit(cls, hit: ClipHit) -> "EvidenceClip":
        clip = hit.clip
        return cls(
            clip_id=clip.clip_id,
            video_id=clip.video_id,
            date=clip.date,
            start_time=clip.start_time,
            end_time=clip.end_time,
            score=hit.score,
            rank=hit.rank,
            text=readable_evidence(clip),
            structured_text=structured_memory_text(clip),
            entities=list(clip.entities),
            events=list(clip.events),
        )


@dataclass(frozen=True)
class EvidenceBundle:
    strategy: str
    video_id: str
    query_date: str
    query_time: float
    clips: list[EvidenceClip]
    day_hits: list[SummaryHit] = field(default_factory=list)
    hour_hits: list[SummaryHit] = field(default_factory=list)
    retrieval_latency_ms: int = 0
    trace: dict[str, Any] = field(default_factory=dict)


EgoRAGResult = EvidenceBundle


def _rank_items(
    query: str | Sequence[str],
    items: Sequence[Any],
    text_fn: Callable[[Any], str],
    top_k: int,
    semantic_client: SemanticEmbeddingClient | None = None,
) -> list[tuple[Any, float]]:
    if not items:
        return []
    queries = [query] if isinstance(query, str) else [str(q) for q in query if str(q).strip()]
    bm25 = BM25Retriever(items, text_fn=text_fn)
    bm25_hits = bm25.search(queries, top_k=len(items))
    bm25_scores = {hit.index: hit.score for hit in bm25_hits}
    max_bm25 = max(bm25_scores.values(), default=0.0) or 1.0

    sem_scores: dict[int, float] = {}
    if semantic_client is not None:
        try:
            doc_vecs = semantic_client.embed([text_fn(item) for item in items])
            q_vecs = semantic_client.embed(queries)
            if doc_vecs.size and q_vecs.size:
                sim = doc_vecs @ q_vecs.T
                best = sim.max(axis=1)
                sem_scores = {i: float(best[i]) for i in range(len(items))}
        except Exception:
            sem_scores = {}

    ranked = []
    for idx, item in enumerate(items):
        lex = bm25_scores.get(idx, 0.0) / max_bm25
        sem = max(0.0, sem_scores.get(idx, 0.0))
        combined = 0.55 * lex + 0.45 * sem if sem_scores else lex
        ranked.append((idx, item, combined))
    ranked.sort(key=lambda row: (-row[2], row[0]))
    return [(item, round(score, 6)) for _, item, score in ranked[:top_k]]


def rank_clip_memories(
    query: str | Sequence[str],
    clips: Sequence[ClipMemory],
    top_k: int = 3,
    use_structured: bool = False,
    semantic_client: SemanticEmbeddingClient | None = None,
) -> list[tuple[ClipMemory, float]]:
    text_fn = (lambda c: c.combined_text) if use_structured else (lambda c: f"{c.visual_caption} {c.transcript}".strip())
    return _rank_items(query, clips, text_fn, top_k=top_k, semantic_client=semantic_client)


class HierarchicalEgoRAG:
    """Two-stage hierarchical retrieval: day -> hour -> clip, strictly respecting query time."""

    def __init__(
        self,
        memory: HierarchicalMemoryBank,
        semantic_client: SemanticEmbeddingClient | None = None,
        top_days: int = 2,
        top_hours: int = 3,
        top_clips: int = 3,
    ) -> None:
        self.memory = memory
        self.semantic_client = semantic_client
        self.top_days = top_days
        self.top_hours = top_hours
        self.top_clips = top_clips

    def retrieve(
        self,
        query: str | Sequence[str],
        video_id: str,
        query_date: str,
        query_time: float,
        use_structured: bool = False,
        top_clips: int | None = None,
    ) -> EvidenceBundle:
        import time

        started = time.perf_counter()
        k_clips = top_clips or self.top_clips

        days = self.memory.eligible_days(video_id, query_date, query_time)
        ranked_days = _rank_items(query, days, lambda s: s.summary, self.top_days, self.semantic_client)
        day_hits = [SummaryHit(summary=s, score=sc, rank=r) for r, (s, sc) in enumerate(ranked_days, 1)]
        selected_days = {hit.summary.date for hit in day_hits}

        hours = [
            h
            for h in self.memory.eligible_hours(video_id, query_date, query_time)
            if not selected_days or h.date in selected_days
        ]
        ranked_hours = _rank_items(query, hours, lambda s: s.summary, self.top_hours, self.semantic_client)
        hour_hits = [SummaryHit(summary=s, score=sc, rank=r) for r, (s, sc) in enumerate(ranked_hours, 1)]
        allowed_clip_ids = {cid for hit in hour_hits for cid in hit.summary.clip_ids}

        eligible = self.memory.eligible_clips(video_id, query_date, query_time)
        candidates = [c for c in eligible if not allowed_clip_ids or c.clip_id in allowed_clip_ids]
        if not candidates:
            candidates = eligible

        ranked_clips = rank_clip_memories(
            query,
            candidates,
            top_k=k_clips,
            use_structured=use_structured,
            semantic_client=self.semantic_client,
        )
        clip_hits = [ClipHit(clip=c, score=sc, rank=r) for r, (c, sc) in enumerate(ranked_clips, 1)]
        latency_ms = round((time.perf_counter() - started) * 1000)

        return EvidenceBundle(
            strategy="M2+" if use_structured else "M2",
            video_id=video_id,
            query_date=query_date,
            query_time=float(query_time),
            clips=[EvidenceClip.from_hit(hit) for hit in clip_hits],
            day_hits=day_hits,
            hour_hits=hour_hits,
            retrieval_latency_ms=latency_ms,
            trace={
                "eligible_clips": len(eligible),
                "candidate_clips": len(candidates),
                "top_days": len(day_hits),
                "top_hours": len(hour_hits),
                "use_structured": use_structured,
            },
        )
