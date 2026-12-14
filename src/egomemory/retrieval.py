"""BM25, semantic embedding, listwise reranking, and hierarchical EgoRAG retrieval."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path
import re
import time
from typing import Any, Callable, Sequence

import numpy as np
from openai import OpenAI

from .datasets import expand_retrieval_query
from .memory import (
    ClipMemory,
    HierarchicalMemoryBank,
    TemporalSummary,
    readable_evidence,
    structured_memory_text,
)
from .video import format_clock
from .vlm import _make_client, _retry_delay, _retryable, parse_json_object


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
    """Cached OpenAI-compatible embedding client for dense semantic retrieval."""

    def __init__(
        self,
        cache_dir: Path | None = None,
        provider: str = "siliconflow",
        model: str = "BAAI/bge-m3",
        base_url: str | None = None,
        client: OpenAI | None = None,
    ) -> None:
        self.cache_dir = Path(cache_dir) if cache_dir else None
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.provider = provider
        self.model = model
        self.base_url = base_url
        self._client = client

    def _get_client(self) -> OpenAI:
        if self._client is None:
            self._client = _make_client(self.provider, self.base_url)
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


class ClipListwiseReranker:
    """Cached text-only LLM listwise reranker over top candidate clips."""

    def __init__(
        self,
        cache_dir: Path,
        provider: str = "siliconflow",
        model: str = "Qwen/Qwen3-VL-8B-Instruct",
        base_url: str | None = None,
        client: OpenAI | None = None,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.provider = provider
        self.model = model
        self.base_url = base_url
        self._client = client

    def _get_client(self) -> OpenAI:
        if self._client is None:
            self._client = _make_client(self.provider, self.base_url)
        return self._client

    def rerank(
        self,
        query: str,
        clips: Sequence[ClipMemory],
        top_k: int = 3,
    ) -> tuple[list[ClipMemory], dict[str, int]]:
        if len(clips) <= 1:
            return list(clips[:top_k]), {"input_tokens": 0, "output_tokens": 0, "latency_ms": 0}
        candidates = list(clips)
        payload_items = [
            {
                "idx": i + 1,
                "clip_id": c.clip_id,
                "span": f"{format_clock(c.start_time)}-{format_clock(c.end_time)}",
                "text": readable_evidence(c, max_chars=340),
            }
            for i, c in enumerate(candidates)
        ]
        key_raw = json.dumps(
            {"v": "rerank-v1", "model": self.model, "query": query, "items": payload_items, "k": top_k},
            sort_keys=True,
        )
        cache_path = self.cache_dir / f"{hashlib.sha256(key_raw.encode('utf-8')).hexdigest()[:20]}.json"
        if cache_path.exists():
            data = json.loads(cache_path.read_text(encoding="utf-8"))
            order = [int(i) - 1 for i in data.get("selected", []) if isinstance(i, int) and 1 <= i <= len(candidates)]
            picked: list[ClipMemory] = []
            seen: set[int] = set()
            for pos in order:
                if pos not in seen:
                    seen.add(pos)
                    picked.append(candidates[pos])
            for pos, c in enumerate(candidates):
                if len(picked) >= top_k:
                    break
                if pos not in seen:
                    picked.append(c)
            return picked[:top_k], {
                "input_tokens": int(data.get("input_tokens", 0)),
                "output_tokens": int(data.get("output_tokens", 0)),
                "latency_ms": int(data.get("latency_ms", 0)),
            }

        lines = [f"[{it['idx']}] ({it['span']}) {it['text']}" for it in payload_items]
        prompt = (
            f"Question: {query}\n"
            f"Rank the {min(top_k, len(candidates))} most relevant chronological memory clips that directly help answer the question.\n"
            + "\n".join(lines)
            + '\nReturn JSON only: {"selected": [int, ...], "reason": "short"}'
        )
        client = self._get_client()
        started = time.perf_counter()
        resp = None
        for attempt in range(4):
            try:
                resp = client.chat.completions.create(
                    model=self.model,
                    messages=[{"role": "user", "content": prompt}],
                    max_tokens=140,
                    temperature=0.0,
                )
                break
            except Exception as exc:
                if not _retryable(exc) or attempt == 3:
                    raise
                time.sleep(_retry_delay(attempt))
        latency_ms = round((time.perf_counter() - started) * 1000)
        parsed = parse_json_object(resp.choices[0].message.content or "{}")
        raw_sel = parsed.get("selected", [])
        order = [int(x) for x in raw_sel if isinstance(x, (int, float)) or (isinstance(x, str) and x.strip().isdigit())] if isinstance(raw_sel, list) else []
        usage = getattr(resp, "usage", None)
        in_tok = int(getattr(usage, "prompt_tokens", 0) or 0)
        out_tok = int(getattr(usage, "completion_tokens", 0) or 0)
        cache_path.write_text(
            json.dumps({"selected": order, "input_tokens": in_tok, "output_tokens": out_tok, "latency_ms": latency_ms}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        picked = []
        seen = set()
        for num in order:
            pos = num - 1
            if 0 <= pos < len(candidates) and pos not in seen:
                seen.add(pos)
                picked.append(candidates[pos])
        for pos, c in enumerate(candidates):
            if len(picked) >= top_k:
                break
            if pos not in seen:
                picked.append(c)
        return picked[:top_k], {"input_tokens": in_tok, "output_tokens": out_tok, "latency_ms": latency_ms}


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
    dense_text_fn: Callable[[Any], str] | None = None,
    use_rrf: bool = False,
) -> list[tuple[Any, float]]:
    if not items:
        return []
    queries = [query] if isinstance(query, str) else [str(q) for q in query if str(q).strip()]
    bm25 = BM25Retriever(items, text_fn=text_fn)
    bm25_hits = bm25.search(queries, top_k=len(items))
    bm25_scores = {hit.index: hit.score for hit in bm25_hits}
    bm25_ranks = {hit.index: rank for rank, hit in enumerate(bm25_hits, 1)}
    max_bm25 = max(bm25_scores.values(), default=0.0) or 1.0

    sem_scores: dict[int, float] = {}
    sem_ranks: dict[int, int] = {}
    if semantic_client is not None:
        try:
            d_fn = dense_text_fn or text_fn
            doc_vecs = semantic_client.embed([d_fn(item) for item in items])
            q_vecs = semantic_client.embed(queries)
            if doc_vecs.size and q_vecs.size:
                sim = doc_vecs @ q_vecs.T
                best = sim.max(axis=1)
                sem_scores = {i: float(best[i]) for i in range(len(items))}
                ordered_sem = sorted(range(len(items)), key=lambda i: (-sem_scores[i], i))
                sem_ranks = {idx: rank for rank, idx in enumerate(ordered_sem, 1)}
        except Exception:
            sem_scores = {}

    ranked = []
    for idx, item in enumerate(items):
        if sem_scores and use_rrf:
            combined = 1.0 / (60.0 + bm25_ranks[idx]) + 1.0 / (60.0 + sem_ranks[idx])
        else:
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
    use_rrf: bool = False,
) -> list[tuple[ClipMemory, float]]:
    lex_fn = (lambda c: c.combined_text) if use_structured else (lambda c: f"{c.visual_caption} {c.transcript}".strip())
    dense_fn = (lambda c: c.combined_text) if use_rrf else lex_fn
    return _rank_items(query, clips, lex_fn, top_k=top_k, semantic_client=semantic_client, dense_text_fn=dense_fn, use_rrf=use_rrf)


class HierarchicalEgoRAG:
    """Two-stage hierarchical retrieval with optional hybrid fusion, recency anchor, and listwise reranking."""

    def __init__(
        self,
        memory: HierarchicalMemoryBank,
        semantic_client: SemanticEmbeddingClient | None = None,
        reranker: ClipListwiseReranker | None = None,
        top_days: int = 2,
        top_hours: int = 3,
        top_clips: int = 3,
        use_rrf: bool = False,
        expand_queries: bool = False,
        anchor_recent: bool = False,
        candidate_pool: int = 8,
    ) -> None:
        self.memory = memory
        self.semantic_client = semantic_client
        self.reranker = reranker
        self.top_days = top_days
        self.top_hours = top_hours
        self.top_clips = top_clips
        self.use_rrf = use_rrf
        self.expand_queries = expand_queries
        self.anchor_recent = anchor_recent
        self.candidate_pool = candidate_pool

    def retrieve(
        self,
        query: str | Sequence[str],
        video_id: str,
        query_date: str,
        query_time: float,
        use_structured: bool = False,
        top_clips: int | None = None,
    ) -> EvidenceBundle:
        started = time.perf_counter()
        k_clips = top_clips or self.top_clips
        raw_query = query if isinstance(query, str) else " ".join(str(q) for q in query)
        queries = expand_retrieval_query(raw_query) if (self.expand_queries and isinstance(query, str)) else query

        days = self.memory.eligible_days(video_id, query_date, query_time)
        ranked_days = _rank_items(queries, days, lambda s: s.summary, self.top_days, self.semantic_client, use_rrf=self.use_rrf)
        day_hits = [SummaryHit(summary=s, score=sc, rank=r) for r, (s, sc) in enumerate(ranked_days, 1)]
        selected_days = {hit.summary.date for hit in day_hits}

        hours = [
            h
            for h in self.memory.eligible_hours(video_id, query_date, query_time)
            if not selected_days or h.date in selected_days
        ]
        ranked_hours = _rank_items(queries, hours, lambda s: s.summary, self.top_hours, self.semantic_client, use_rrf=self.use_rrf)
        hour_hits = [SummaryHit(summary=s, score=sc, rank=r) for r, (s, sc) in enumerate(ranked_hours, 1)]
        allowed_clip_ids = {cid for hit in hour_hits for cid in hit.summary.clip_ids}

        eligible = self.memory.eligible_clips(video_id, query_date, query_time)
        candidates = [c for c in eligible if not allowed_clip_ids or c.clip_id in allowed_clip_ids]
        if not candidates:
            candidates = eligible

        pool_size = max(k_clips, self.candidate_pool) if self.reranker is not None else k_clips
        ranked_clips = rank_clip_memories(
            queries,
            candidates,
            top_k=pool_size,
            use_structured=use_structured,
            semantic_client=self.semantic_client,
            use_rrf=self.use_rrf,
        )

        rerank_stats = {"input_tokens": 0, "output_tokens": 0, "latency_ms": 0}
        if self.reranker is not None and ranked_clips:
            pool_clips = [c for c, _ in ranked_clips]
            if self.anchor_recent and eligible:
                latest_clip = eligible[-1]
                if all(c.clip_id != latest_clip.clip_id for c in pool_clips):
                    pool_clips.append(latest_clip)
            picked, rerank_stats = self.reranker.rerank(raw_query, pool_clips, top_k=k_clips)
            score_map = {c.clip_id: sc for c, sc in ranked_clips}
            clip_hits = [ClipHit(clip=c, score=score_map.get(c.clip_id, 0.0), rank=r) for r, c in enumerate(picked, 1)]
        else:
            clip_hits = [ClipHit(clip=c, score=sc, rank=r) for r, (c, sc) in enumerate(ranked_clips[:k_clips], 1)]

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
                "rerank_input_tokens": rerank_stats["input_tokens"],
                "rerank_output_tokens": rerank_stats["output_tokens"],
                "rerank_latency_ms": rerank_stats["latency_ms"],
            },
        )
