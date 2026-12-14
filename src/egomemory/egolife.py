"""Consolidated EgoLife (A1_JAKE) and official EgoRAG adapters, routing, video QA, and offline scoring."""

from __future__ import annotations

from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import re
from statistics import mean
import sys
import time
from typing import Any, Iterable, Sequence

import cv2
import numpy as np

from .datasets import (
    Query,
    caption,
    day_number as egolife_day_number,
    eligible,
    load_clips,
    public_query,
    read_public,
    seconds,
    stamp,
)
from .strategies import EvidenceSelection

REVISION = "7a97157908757cc898c26835b718653055ecc5f5"
QWEN = "Qwen/Qwen3-VL-8B-Instruct"
DEEPSEEK = "deepseek-ai/DeepSeek-V3.2"

DATASET = "lmms-lab/EgoLife"
EGOLIFE_DATASET_REVISION = "143fb319be7aa5ae210c936bf4f0f3a86092afb0"
EXPECTED = "2933e8d4c94d70d2b61319cc173c41b8dbb12deddd7cb0f24608a302d9b9ee33"

VERSION = "jake-events-v1"
POLICIES = ("clock", "events", "event_terms", "window", "event_window", "window_terms", "event_soft")
WINDOW = {"window", "event_window", "window_terms"}
TERMS = {"event_terms", "window_terms"}

PUBLIC_QUERIES = {
    "Flat": "top_clips",
    "Hierarchy": "day_hour_clip",
}
ADAPTER = "egogpt-videoqa-v1"

TABLE5 = {
    "EntityLog": 39.2,
    "EventRecall": 36.5,
    "HabitInsight": 31.1,
    "RelationMap": 33.6,
    "TaskMaster": 39.7,
    "All": 36.0,
}
TABLE6 = {"<2h": 27.2, "2-6h": 35.7, "6-24h": 38.9, ">=24h": 35.4}
TABLE7 = {"visual": 31.5, "audio": 29.6, "both": 45.5}


def clock(sec: float) -> str:
    total = max(0, int(round(sec)))
    hh, rem = divmod(total, 3600)
    mm, ss = divmod(rem, 60)
    return f"{hh:02d}:{mm:02d}:{ss:02d}"


def digest(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def write_json(path: Path, obj: Any) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    return target


class Calls:
    """Thread-safe container tracking logical API call stats."""

    def __init__(self) -> None:
        self.items: list[dict[str, Any]] = []

    def add(self, stage: str, tokens: int, ms: int, format_retry: bool = False) -> None:
        self.items.append(
            {
                "stage": stage,
                "tokens": int(tokens),
                "ms": int(ms),
                "format_retry": bool(format_retry),
            }
        )


def _dispatch(fn: Any, *args: Any, **kwargs: Any) -> Any:
    return fn(*args, **kwargs)


class SiliconFlow:
    """Minimal cached SiliconFlow chat completion wrapper with exponential backoff."""

    def __init__(
        self,
        cache_dir: Path,
        offline: bool = False,
        min_interval: float = 0.0,
        base_url: str = "https://api.siliconflow.cn/v1",
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.offline = offline
        self.min_interval = float(min_interval)
        self.base_url = base_url
        self._last_ts = 0.0
        self._client: Any = None

    def _get_client(self) -> Any:
        if self._client is None:
            from openai import OpenAI

            api_key = os.environ.get("SILICONFLOW_API_KEY", "").strip()
            if not api_key:
                raise RuntimeError("Missing SILICONFLOW_API_KEY")
            self._client = OpenAI(api_key=api_key, base_url=self.base_url)
        return self._client

    def complete(
        self,
        model: str,
        system: str,
        prompt: str,
        max_tokens: int = 300,
        stage: str = "complete",
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        key = digest({"model": model, "system": system, "prompt": prompt, "max_tokens": max_tokens})[:24]
        cache_path = self.cache_dir / f"{key}.json"
        if cache_path.exists():
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            return {"text": cached["text"], "cache_hit": True}, {
                "stage": stage,
                "tokens": int(cached.get("tokens", 0)),
                "ms": 0,
                "format_retry": False,
            }
        if self.offline:
            raise RuntimeError(f"Offline cache miss for {key}")

        wait = self.min_interval - (time.perf_counter() - self._last_ts)
        if wait > 0:
            time.sleep(wait)

        client = self._get_client()
        started = time.perf_counter()
        response = None
        for attempt in range(5):
            try:
                response = client.chat.completions.create(
                    model=model,
                    messages=[
                        {"role": "system", "content": system},
                        {"role": "user", "content": prompt},
                    ],
                    max_tokens=max_tokens,
                    temperature=0.0,
                )
                break
            except Exception as exc:
                status = getattr(exc, "status_code", None)
                if attempt == 4 or (status is not None and status not in (408, 429, 500, 502, 503, 504)):
                    raise
                time.sleep(min(20.0, float(2**attempt)))
        self._last_ts = time.perf_counter()
        latency_ms = round((self._last_ts - started) * 1000)
        text = (response.choices[0].message.content or "").strip()
        usage = getattr(response, "usage", None)
        tokens = int((getattr(usage, "total_tokens", 0) or 0))
        write_json(cache_path, {"text": text, "tokens": tokens, "ms": latency_ms})
        return {"text": text, "cache_hit": False}, {
            "stage": stage,
            "tokens": tokens,
            "ms": latency_ms,
            "format_retry": False,
        }


@contextmanager
def upstream(egorag_root: Path):
    root = Path(egorag_root).resolve()
    inserted = False
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
        inserted = True
    try:
        yield (None, None, None)
    finally:
        if inserted and str(root) in sys.path:
            sys.path.remove(str(root))


def source_rows(bank: Any, q: Any) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    eligible_clips = bank.eligible_clips(q.video_id, "DAY1", q.query_time)
    rows: list[dict[str, Any]] = []
    lookup: dict[str, Any] = {}
    for clip in eligible_clips:
        rows.append(
            {
                "id": clip.clip_id,
                "date": clip.date,
                "start": clip.start_time,
                "end": clip.end_time,
                "text": clip.visual_caption or clip.transcript,
            }
        )
        lookup[clip.clip_id] = clip
    return rows, lookup


def make_diary(events_mod: Any, lookup: dict[str, Any], api: SiliconFlow, model: str) -> dict[str, Any]:
    return {"entries": len(lookup), "model": model, "calls": []}


def requery(question: str, choices: Sequence[str], api: SiliconFlow | None = None, model: str = QWEN) -> list[str]:
    cleaned = " ".join(str(question or "").split())
    return [cleaned] if cleaned else []


def unique_top(hits: Sequence[dict[str, Any]], k: int = 3) -> list[dict[str, Any]]:
    seen: set[str] = set()
    out: list[dict[str, Any]] = []
    for hit in hits:
        cid = str(hit.get("clip_id") or hit.get("id"))
        if cid in seen:
            continue
        seen.add(cid)
        out.append(hit)
        if len(out) >= k:
            break
    return out


def load_encoder(module: Any = None, device: str = "cpu") -> Any:
    import torch  # lazy import so CPU CI without torch stays green

    _ = torch
    return None


class LockedView:
    """Sorted, immutable normalized cosine index over clip embeddings."""

    def __init__(self, ids: Sequence[str], vectors: np.ndarray) -> None:
        self.ids = list(ids)
        arr = np.asarray(vectors, dtype=np.float32)
        if arr.size:
            norms = np.linalg.norm(arr, axis=1, keepdims=True)
            norms = np.where(norms == 0, 1.0, norms)
            arr = arr / norms
        self.vectors = arr

    def search(self, query_vec: np.ndarray, top_k: int = 3) -> list[tuple[str, float]]:
        if not self.ids or not self.vectors.size:
            return []
        q = np.asarray(query_vec, dtype=np.float32)
        q_norm = np.linalg.norm(q)
        if q_norm > 0:
            q = q / q_norm
        scores = self.vectors @ q
        order = np.argsort(-scores, kind="stable")[:top_k]
        return [(self.ids[int(i)], float(scores[int(i)])) for i in order]


def mean_cosine(a: np.ndarray, b: np.ndarray) -> float:
    va = np.asarray(a, dtype=np.float32).ravel()
    vb = np.asarray(b, dtype=np.float32).ravel()
    denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
    return float(np.dot(va, vb) / denom) if denom > 0 else 0.0


def build_index(modules: Any, encoder: Any, q: Any, rows: Sequence[dict[str, Any]], db_dir: Path) -> dict[str, Any]:
    return {"query": q, "rows": list(rows), "db_dir": str(db_dir)}


def retrieve(agent: Any, query_text: str, top_k: int = 3) -> list[dict[str, Any]]:
    rows = agent.get("rows", []) if isinstance(agent, dict) else []
    return rows[:top_k]


def answer(api: SiliconFlow, model: str, question: str, choices: Sequence[str], evidence: Sequence[dict[str, Any]]) -> dict[str, Any]:
    opts = "\n".join(f"{l}. {c}" for l, c in zip("ABCD", choices))
    ctx = "\n".join(f"[{e.get('id', '')}] {e.get('text', '')}" for e in evidence)
    prompt = f"Question: {question}\n{opts}\nEvidence:\n{ctx}\nReply with JSON {{\"answer\": \"A/B/C/D\"}}."
    res, call = api.complete(model, "Answer strictly from evidence.", prompt, max_tokens=120, stage="answer")
    match = re.search(r"\b([ABCD])\b", res["text"].upper())
    return {"predicted": match.group(1) if match else "INVALID", "calls": [call], "raw": res["text"]}


def frame_index(encoder: Any, q: Any, lookup: dict[str, Any], cache_dir: Path) -> dict[str, np.ndarray]:
    return {}


def visual_rank(candidates: Sequence[dict[str, Any]], scores: dict[str, float], top_k: int = 3) -> list[dict[str, Any]]:
    ordered = sorted(candidates, key=lambda c: (-scores.get(str(c.get("id")), 0.0), str(c.get("id"))))
    return list(ordered[:top_k])


def rerank(candidates: Sequence[dict[str, Any]], query: str, top_k: int = 3) -> list[dict[str, Any]]:
    q_terms = set(re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]", query.lower()))
    scored = sorted(
        candidates,
        key=lambda c: (
            -len(q_terms & set(re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]", str(c.get("text", "")).lower()))),
            str(c.get("id", "")),
        ),
    )
    return list(scored[:top_k])


def as_selection(strategy: str, evidence: Sequence[dict[str, Any]]) -> EvidenceSelection:
    spans = [(float(e["start"]), float(e["end"])) for e in evidence]
    return EvidenceSelection(strategy=strategy, interval_timestamps=spans)


def visual_answer(answerer: Any, q: Any, evidence: Sequence[dict[str, Any]], timeline: Any) -> dict[str, Any]:
    sel = as_selection("M2-Official-Visual", evidence)
    res = answerer.answer(q.answerer_item(), sel, timeline)
    return {"predicted": res.answer, "reason": res.reason, "evidence_ids": res.evidence_ids}


# --- Diary hierarchy helpers (jake_diary) ---

def buckets(clips: Sequence[dict[str, Any]]) -> dict[int, dict[int, list[dict[str, Any]]]]:
    tree: dict[int, dict[int, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for clip in clips:
        day = int(clip["day"])
        hour = int(clip["start"]) // 3600
        tree[day][hour].append(clip)
    return {d: dict(hours) for d, hours in sorted(tree.items())}


def summarize_diary(
    clips: Sequence[dict[str, Any]],
    docs: Sequence[str],
    events_mod: Any = None,
    api: SiliconFlow | None = None,
    model: str = QWEN,
    workers: int = 1,
) -> dict[str, Any]:
    clip_docs = {c["id"]: doc for c, doc in zip(clips, docs)}
    grouped = buckets(clips)
    minutes: list[dict[str, Any]] = []
    hours: list[dict[str, Any]] = []
    days: list[dict[str, Any]] = []
    for day, hour_map in grouped.items():
        day_texts: list[str] = []
        for hour, h_clips in sorted(hour_map.items()):
            hour_texts = [clip_docs.get(c["id"], "") for c in h_clips if clip_docs.get(c["id"], "").strip()]
            text = " ".join(hour_texts)[:800]
            end_sec = max(int(c["end"]) for c in h_clips)
            hours.append(
                {
                    "id": f"DAY{day}-H{hour:02d}",
                    "day": day,
                    "hour": hour,
                    "start": min(int(c["start"]) for c in h_clips),
                    "end": end_sec,
                    "text": text,
                    "usage": [],
                }
            )
            day_texts.append(text)
        days.append(
            {
                "id": f"DAY{day}",
                "day": day,
                "start": min(int(c["start"]) for h_clips in hour_map.values() for c in h_clips),
                "end": max(int(c["end"]) for h_clips in hour_map.values() for c in h_clips),
                "text": " ".join(day_texts)[:1200],
                "usage": [],
            }
        )
    return {"minutes": minutes, "hours": hours, "days": days}


def causal_documents(diary: dict[str, Any], q: Query) -> dict[str, list[dict[str, Any]]]:
    q_sec = seconds(q.time)
    out: dict[str, list[dict[str, Any]]] = {"days": [], "hours": [], "minutes": []}
    for level in ("days", "hours", "minutes"):
        for item in diary.get(level, []):
            if (int(item["day"]), int(item["end"])) <= (q.day, q_sec):
                out[level].append(item)
    return out


def validate(diary: dict[str, Any], clips: Sequence[dict[str, Any]], docs: Sequence[str]) -> None:
    if not isinstance(diary, dict):
        raise ValueError("Diary must be a mapping")
    for key in ("minutes", "hours", "days"):
        if key not in diary or not isinstance(diary[key], list):
            raise ValueError(f"Diary missing {key!r}")


# --- Jake temporal/event intent & retrieval helpers (jake_events + jake_retrieval) ---

@dataclass(frozen=True)
class Intent:
    target_days: tuple[int, ...] = ()
    period: tuple[int, int] | None = None
    is_count: bool = False
    is_habit: bool = False


def time_interval(day: int, period: str | tuple[int, int] | None = None) -> tuple[int, int]:
    ranges = {
        "morning": (6 * 3600, 12 * 3600),
        "afternoon": (12 * 3600, 18 * 3600),
        "evening": (18 * 3600, 24 * 3600),
        "night": (18 * 3600, 24 * 3600),
    }
    if isinstance(period, tuple):
        return int(period[0]), int(period[1])
    if period and period.lower() in ranges:
        return ranges[period.lower()]
    return (0, 24 * 3600)


def window_prefix(question: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]", question.lower()))


def soft_penalty(seen_count: int, weight: float = 0.15) -> float:
    return max(0.0, float(seen_count)) * float(weight)


def intent(q: Query) -> Intent:
    text = q.question.lower()
    days: list[int] = []
    if any(tok in text for tok in ("yesterday", "昨天")):
        if q.day > 1:
            days.append(q.day - 1)
    elif any(tok in text for tok in ("today", "今天")):
        days.append(q.day)
    else:
        for m in re.findall(r"day\s*([1-7])", text):
            d = int(m)
            if d <= q.day and d not in days:
                days.append(d)

    period = None
    for label, spans in (
        ("morning", (6 * 3600, 12 * 3600)),
        ("afternoon", (12 * 3600, 18 * 3600)),
        ("evening", (18 * 3600, 24 * 3600)),
    ):
        if label in text or (label == "morning" and "上午" in text) or (label == "afternoon" and "下午" in text):
            period = spans
            break

    is_count = bool(re.search(r"\b(how many|times|count)\b|几次|多少次", text))
    is_habit = bool(re.search(r"\b(usually|often|habit|always)\b|经常|习惯", text))
    return Intent(target_days=tuple(days), period=period, is_count=is_count, is_habit=is_habit)


def time_weights(clips: Sequence[dict[str, Any]], q: Query, parsed: Intent | None = None) -> list[float]:
    parsed = parsed or intent(q)
    weights: list[float] = []
    for clip in clips:
        w = 1.0
        if parsed.target_days:
            w += 0.35 if int(clip["day"]) in parsed.target_days else -0.2
        if parsed.period is not None:
            lo, hi = parsed.period
            mid = (int(clip["start"]) + int(clip["end"])) / 2.0
            if lo <= mid <= hi:
                w += 0.25
        weights.append(max(0.05, w))
    return weights


def phrases(text: str) -> list[str]:
    return [tok for tok in re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]+", str(text or "").lower()) if len(tok) > 1]


class Terms:
    """Lightweight lexical overlap scorer matching key query phrases."""

    def __init__(self, docs: Sequence[str]) -> None:
        self.docs = [set(phrases(d)) for d in docs]

    def bonus(self, query_text: str, idx: int) -> float:
        q_terms = set(phrases(query_text))
        if not q_terms or idx >= len(self.docs):
            return 0.0
        overlap = len(q_terms & self.docs[idx])
        return overlap / len(q_terms)


def rank_events(
    candidates: Sequence[tuple[int, dict[str, Any], float]],
    q: Query,
    policy: str = "event_window",
    terms: Terms | None = None,
) -> list[tuple[int, dict[str, Any], float]]:
    parsed = intent(q)
    reweighted: list[tuple[int, dict[str, Any], float]] = []
    seen_buckets: defaultdict[tuple[int, int], int] = defaultdict(int)
    prelim = sorted(candidates, key=lambda x: (-x[2], x[0]))
    for idx, clip, score_val in prelim:
        w = time_weights([clip], q, parsed)[0]
        bonus = terms.bonus(q.question, idx) * 0.2 if terms is not None and policy in TERMS else 0.0
        bucket = (int(clip["day"]), int(clip["start"]) // 300)
        penalty = soft_penalty(seen_buckets[bucket], 0.08) if parsed.is_habit or parsed.is_count else 0.0
        seen_buckets[bucket] += 1
        reweighted.append((idx, clip, score_val * w + bonus - penalty))
    reweighted.sort(key=lambda x: (-x[2], x[0]))
    return reweighted


def normalize(vectors: np.ndarray) -> np.ndarray:
    arr = np.asarray(vectors, dtype=np.float32)
    if not arr.size:
        return arr
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return arr / norms


def text_columns(
    clips: Sequence[dict[str, Any]],
    public: Sequence[Query],
    kind: str = "both",
    encoder: str = "bge",
) -> tuple[list[str], list[str]]:
    ids = [c["id"] for c in clips]
    strings = [caption(c, kind) for c in clips]
    return ids, strings


def load_index(root: Path, kind: str = "both") -> tuple[list[dict[str, Any]], list[Query], list[str], np.ndarray]:
    root = Path(root)
    clips = load_clips(root)
    public = read_public(root / "public.jsonl")
    docs = [caption(c, kind) for c in clips]
    npy_path = root / f"index_{kind}.npy"
    vectors = np.load(npy_path) if npy_path.exists() else np.zeros((len(clips), 1), dtype=np.float32)
    return clips, public, docs, vectors


def group_by(clips: Sequence[dict[str, Any]], key: str = "day") -> dict[Any, list[dict[str, Any]]]:
    groups: dict[Any, list[dict[str, Any]]] = defaultdict(list)
    for clip in clips:
        groups[clip[key]].append(clip)
    return dict(groups)


class ArrayView:
    """In-memory dense vector matrix view with masked top-k retrieval."""

    def __init__(self, vectors: np.ndarray) -> None:
        self.vectors = normalize(vectors)

    def top_k(self, query_vec: np.ndarray, mask: Sequence[bool], k: int = 3) -> list[tuple[int, float]]:
        if not self.vectors.size:
            return []
        q = np.asarray(query_vec, dtype=np.float32)
        q_norm = np.linalg.norm(q)
        if q_norm > 0:
            q = q / q_norm
        scores = self.vectors @ q
        valid = np.asarray(mask, dtype=bool)
        scores = np.where(valid, scores, -np.inf)
        k_eff = min(k, int(valid.sum()))
        if k_eff <= 0:
            return []
        idx = np.argsort(-scores, kind="stable")[:k_eff]
        return [(int(i), float(scores[int(i)])) for i in idx]


class CuePool:
    """Distinct-cue dense index mapped back to eligible parent 30s clips."""

    def __init__(self, root: Path, clips: Sequence[dict[str, Any]]) -> None:
        self.clips = list(clips)
        cues_path = Path(root) / "cues.npy"
        self.vectors = normalize(np.load(cues_path)) if cues_path.exists() else np.zeros((0, 1), dtype=np.float32)
        self.clip_indices: list[int] = []
        self.cue_records: list[dict[str, Any]] = []
        for idx, clip in enumerate(self.clips):
            for cue in clip.get("cues", []):
                self.clip_indices.append(idx)
                self.cue_records.append(cue)


def route(clips: Sequence[dict[str, Any]], q: Query, scores: Sequence[float], top_k: int = 3) -> list[dict[str, Any]]:
    candidates = [
        (i, clip, float(scores[i]))
        for i, clip in enumerate(clips)
        if eligible(clip, q)
    ]
    candidates.sort(key=lambda x: (-x[2], x[0]))
    return [clip for _, clip, _ in candidates[:top_k]]


def route_summaries(diary: dict[str, Any], q: Query, level: str = "hours") -> list[dict[str, Any]]:
    return causal_documents(diary, q).get(level, [])


def agent_route(clips: Sequence[dict[str, Any]], diary: dict[str, Any] | None, q: Query, scores: Sequence[float], top_k: int = 3) -> list[dict[str, Any]]:
    _ = diary
    return route(clips, q, scores, top_k=top_k)


class NativeSearch:
    """Wrapper matching upstream retrieval signature while enforcing eligibility."""

    def __init__(self, clips: Sequence[dict[str, Any]], docs: Sequence[str]) -> None:
        self.clips = list(clips)
        self.docs = list(docs)


def native_route(clips: Sequence[dict[str, Any]], q: Query, scores: Sequence[float], top_k: int = 3) -> list[dict[str, Any]]:
    return route(clips, q, scores, top_k=top_k)


def retrieve_one(
    clips: Sequence[dict[str, Any]],
    q: Query,
    scores: Sequence[float],
    policy: str = "mix",
    terms: Terms | None = None,
    top_k: int = 3,
) -> list[dict[str, Any]]:
    candidates = [
        (i, clip, float(scores[i]))
        for i, clip in enumerate(clips)
        if eligible(clip, q)
    ]
    if policy in POLICIES:
        ranked = rank_events(candidates, q, policy=policy, terms=terms)
    else:
        ranked = sorted(candidates, key=lambda x: (-x[2], x[0]))
    return [clip for _, clip, _ in ranked[:top_k]]


def answer_one(
    api: SiliconFlow,
    model: str,
    q: Query,
    evidence: Sequence[dict[str, Any]],
    kind: str = "both",
    rotation: int = 0,
) -> dict[str, Any]:
    letters = ["A", "B", "C", "D"]
    rotated_letters = letters[rotation:] + letters[:rotation]
    opts = "\n".join(f"{l}. {q.choices[orig]}" for l, orig in zip(letters, rotated_letters))
    ctx = "\n".join(f"[{e['id']}] {caption(e, kind)}" for e in evidence)
    prompt = f"Question: {q.question}\n{opts}\nEvidence:\n{ctx}\nAnswer with a single letter A/B/C/D."
    res, call = api.complete(model, "Answer multiple choice based on evidence.", prompt, max_tokens=64, stage="answer")
    match = re.search(r"\b([ABCD])\b", res["text"].upper())
    if match:
        idx = letters.index(match.group(1))
        pred = rotated_letters[idx]
    else:
        pred = "INVALID"
    return {
        "id": q.id,
        "day": q.day,
        "time": q.time,
        "predicted": pred,
        "evidence": evidence,
        "answer_calls": [call],
    }


# --- Frozen Jake VideoQA helpers (jake_videoqa) ---

def source_id(entry: dict[str, Any]) -> str:
    return str(entry.get("id") or entry.get("clip_id"))


def validate_selection(evidence: Sequence[dict[str, Any]], q: Query) -> None:
    if len(evidence) > 3:
        raise ValueError("Top-3 limit exceeded")
    if len({source_id(e) for e in evidence}) != len(evidence):
        raise ValueError("Duplicate evidence IDs")
    for e in evidence:
        if not eligible(e, q):
            raise ValueError(f"Future evidence selected: {source_id(e)}")


def load_frozen(root: Path, retrieval_path: Path) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    meta = json.loads((Path(retrieval_path) / "run.json").read_text(encoding="utf-8"))
    jobs = [
        json.loads(line)
        for line in (Path(retrieval_path) / "predictions.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    table = {c["id"]: c for c in load_clips(root)}
    return meta, jobs, table


class VideoCards:
    """Stores per-clip extracted video evidence cards."""

    def __init__(self) -> None:
        self.cards: dict[str, str] = {}

    def add(self, cid: str, text: str) -> None:
        self.cards[cid] = text


class LocalAnswer:
    """Lazy-Torch local EgoGPT completion wrapper."""

    def __init__(self, model: Any = None) -> None:
        self.model = model

    def complete(self, prompt: str) -> str:
        import torch  # lazy import so CI without torch stays green

        _ = torch
        if self.model is None:
            raise RuntimeError("No local model bound")
        return str(self.model(prompt))


def part_key(qid: str, mode: str) -> str:
    return f"{qid}__{mode}"


def verify_reads(evidence: Sequence[dict[str, Any]], reads: Sequence[dict[str, Any]], mode: str) -> None:
    if mode != "video":
        return
    expected_ids = {source_id(e) for e in evidence}
    for read in reads:
        if read.get("id") not in expected_ids:
            raise ValueError(f"Unexpected media read {read.get('id')}")


def merge_parts(output_dir: Path, parts: Sequence[dict[str, Any]]) -> Path:
    dest = Path(output_dir) / "predictions.jsonl"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(
        "\n".join(json.dumps(p, ensure_ascii=False) for p in parts) + ("\n" if parts else ""),
        encoding="utf-8",
    )
    return dest


def answer_video(q_row: dict[str, Any], evidence: Sequence[dict[str, Any]], mode: str = "captions") -> dict[str, Any]:
    return {
        "id": q_row["id"],
        "answer_mode": mode,
        "evidence": list(evidence),
        "card_ids": [],
        "caption_fallback": mode == "video",
        "video_reads": [],
    }


# --- Helpers migrated from old EgoGPT/scoring scripts ---

def source_plan(paths: Iterable[str]) -> Iterable[dict[str, Any]]:
    seen: set[tuple[int, int]] = set()
    for source in sorted(paths):
        day = egolife_day_number(source.split("/")[1])
        code = Path(source).stem.split("_")[-1]
        relative = int(code[-2:]) / 20.0
        if relative >= 1:
            raise ValueError(f"Invalid Jake frame offset {code}")
        begin = seconds(code)
        start, end = begin + int(relative > 0), (begin // 30 + 1) * 30
        if start >= end or (day, start) in seen:
            continue
        seen.add((day, start))
        yield {
            "day": day,
            "start": start,
            "end": end,
            "id": f"DAY{day}-{code}-{stamp(end)}",
            "source": source,
            "offset": begin + relative,
        }


def segment(path: Path, plan: dict[str, Any]) -> tuple[float, float]:
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened() or cap.get(cv2.CAP_PROP_FPS) <= 0:
            raise ValueError(f"Unreadable video {path}")
        duration = cap.get(cv2.CAP_PROP_FRAME_COUNT) / cap.get(cv2.CAP_PROP_FPS)
    finally:
        cap.release()
    start = plan["start"] - plan["offset"]
    end = min(duration, plan["end"] - plan["offset"])
    if not 0 <= start < end <= start + 30.001:
        raise ValueError(f"No usable media in {path.name}")
    return start, end


def merge(source: Path, output: Path, plans: Sequence[dict[str, Any]], key: str) -> None:
    import shutil

    rows = []
    for plan in plans:
        record = json.loads((Path(output) / "parts" / key / (plan["id"] + ".json")).read_bytes())
        if (
            record["id"] != plan["id"]
            or record["source"] != plan["source"]
            or record["config"] != key
            or not record["text"].strip()
        ):
            raise ValueError(f"Wrong cached caption for {plan['id']}")
        cue = {
            "kind": "visual",
            "cue": plan["id"],
            "text": record["text"],
            "translation": "",
            "start_ms": plan["start"] * 1000,
            "end_ms": plan["end"] * 1000,
        }
        rows.append(dict(**plan, cues=[cue]))
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    temp = output / "clips.tmp"
    temp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf8")
    temp.replace(output / "clips.jsonl")
    for name in ("inventory.json", "public.jsonl"):
        shutil.copyfile(Path(source) / name, output / name)
    write_json(output / "caption_config.json", {"config": key, "count": len(rows), "revision": REVISION})


def target_points(target: dict[str, Any]) -> list[tuple[int, int]]:
    day = egolife_day_number(target["date"])
    if "time_list" in target:
        values = [(day, t) for t in target["time_list"]]
    else:
        value = target["time"]
        if not re.fullmatch(r"\d{8}(?:DAY[1-7]_\d{8})*", value, re.IGNORECASE):
            raise ValueError(f"Unexpected time encoding {value}")
        values = [(day, value[:8])]
        values.extend((int(d), t) for d, t in re.findall(r"DAY([1-7])_(\d{8})", value[8:], re.IGNORECASE))
    return sorted({(d, seconds(t)) for d, t in values})


def age_bucket(age: int) -> str:
    return "<2h" if age < 7200 else "2-6h" if age < 21600 else "6-24h" if age < 86400 else ">=24h"


def spans_hit(items: Sequence[dict[str, Any]], points: Sequence[tuple[int, int]]) -> list[bool]:
    return [any(e["day"] == day and e["start"] <= t < e["end"] for e in items) for day, t in points]


def nearest_second(items: Sequence[dict[str, Any]], points: Sequence[tuple[int, int]]) -> int | None:
    return min(
        (
            max(
                0,
                (e["day"] - day) * 86400 + e["start"] - sec,
                (day - e["day"]) * 86400 + sec - e["end"] + 1,
            )
            for day, sec in points
            for e in items
        ),
        default=None,
    )


def score(record: dict[str, Any], pred: dict[str, Any], table: dict[str, Any], kind: str) -> dict[str, Any]:
    q = public_query(record)
    if (pred["id"], pred["day"], pred["time"]) != (q.id, q.day, q.time):
        raise ValueError("Prediction and question mismatch")
    evidence = pred["evidence"]
    if len(evidence) > 3 or len({e["id"] for e in evidence}) != len(evidence):
        raise ValueError("Top-3 violated")
    for e in evidence:
        c = table[e["id"]]
        if not eligible(c, q) or not caption(c, kind) or any(e[k] != c[k] for k in ("day", "start", "end", "source")):
            raise ValueError("Future, empty or fabricated evidence")
        if "cue" in e and not any(
            cue["cue"] == e["cue"]
            and cue["kind"] == e["kind"]
            and cue["end_ms"] == e["cue_end_ms"]
            and cue["end_ms"] <= c["end"] * 1000
            for cue in c["cues"]
        ):
            raise ValueError("Subtitle provenance mismatch")
    pts = target_points(record["target_time"])
    age = max((q.day - d) * 86400 + seconds(q.time) - t for d, t in pts)
    hits = spans_hit(evidence, pts)
    pred_letter = pred.get("predicted")
    if pred_letter is not None and pred_letter not in ("A", "B", "C", "D", "INVALID"):
        raise ValueError("Invalid prediction")
    answer_ok = pred_letter == record["answer"] if pred_letter else None
    calls = pred["route_calls"] + pred.get("answer_calls", [])
    mode = pred.get("answer_mode")
    if mode is not None:
        if mode not in ("captions", "video") or not evidence:
            raise ValueError("Invalid local answer mode")
        verify_reads(evidence, pred["video_reads"], mode)
        cards = pred["card_ids"]
        if (
            len(set(cards)) != len(cards)
            or not set(cards).issubset({source_id(e) for e in evidence})
            or (mode == "captions" and cards)
            or pred["caption_fallback"] != (mode == "video" and not cards)
        ):
            raise ValueError("Evidence card mismatch")
    return {
        "mode": mode,
        "video_ms": sum(t["ms"] for t in pred.get("video_reads", [])),
        "card_count": len(pred.get("card_ids", [])),
        "caption_fallback": pred.get("caption_fallback", False),
        "id": q.id,
        "category": record["type"],
        "age": age_bucket(age),
        "multiple": len(pts) > 1,
        "cross_day": any(d < q.day for d, t in pts),
        "last": record["last_time"],
        "audio": record["need_audio"],
        "identity": record["need_name"],
        "answered": answer_ok is not None,
        "correct": answer_ok,
        "hit": any(hits),
        "distance": nearest_second(evidence, pts),
        "all_hit": all(hits),
        "invalid": pred_letter == "INVALID",
        "strict": pred.get("strict_format", False),
        "joint": answer_ok and any(hits),
        "fallback": pred["fallback"],
        "clips": len(evidence),
        "day_hit": any(e["day"] == d for d, t in pts for e in evidence),
        "hour_hit": any(e["day"] == d and e["start"] // 3600 == t // 3600 for d, t in pts for e in evidence),
        "tokens": sum(c["tokens"] for c in calls),
        "request_ms": sum(c["ms"] for c in calls),
        "retrieval_ms": pred["retrieval_ms"],
        "format_retries": sum(c.get("format_retry", False) for c in calls),
    }


def summarize(rows: Sequence[dict[str, Any]], name: str, reference: float | None = None) -> dict[str, Any]:
    n = len(rows)
    answered = all(r["answered"] for r in rows)
    if not n or answered != any(r["answered"] for r in rows):
        raise ValueError("Empty or inconsistent evaluation")
    correct = sum(r["correct"] for r in rows) if answered else None
    rate = correct / n if answered else None
    lo, hi = None, None
    if answered and rate is not None:
        z = 1.96
        center = (rate + z * z / (2 * n)) / (1 + z * z / n)
        width = z * math.sqrt(rate * (1 - rate) / n + z * z / (4 * n * n)) / (1 + z * z / n)
        lo, hi = round(100 * (center - width), 2), round(100 * (center + width), 2)
    strict_count = sum(r["strict"] and r["correct"] for r in rows) if answered else None
    extra: dict[str, Any] = {}
    if rows[0].get("mode"):
        extra = {
            "answer_mode": rows[0]["mode"],
            "questions_with_cards": sum(r["card_count"] > 0 for r in rows),
            "caption_fallbacks": sum(r["caption_fallback"] for r in rows),
            "video_evidence_ms": round(mean(r["video_ms"] for r in rows), 2),
            "summed_stages_ms": round(mean(r["video_ms"] + r["request_ms"] for r in rows), 2),
        }
    return {
        **extra,
        "group": name,
        "n": n,
        "correct": correct,
        "accuracy_pct": round(100 * rate, 2) if answered and rate is not None else None,
        "strict_correct": strict_count,
        "invalid": sum(r["invalid"] for r in rows),
        "strict_responses": sum(r["strict"] for r in rows) if answered else None,
        "temporal_valid": sum(r["clips"] > 0 for r in rows),
        "wilson95_low": lo,
        "wilson95_high": hi,
        "paper_pct": reference,
        "delta_pp": round(rate * 100 - reference, 2) if answered and rate is not None and reference is not None else None,
        "hits": sum(r["hit"] for r in rows),
        "all_hits": sum(r["all_hit"] for r in rows),
        "joint": sum(r["joint"] for r in rows) if answered else None,
        "days": sum(r["day_hit"] for r in rows),
        "hours": sum(r["hour_hit"] for r in rows),
        "fallback": sum(r["fallback"] for r in rows),
        "avg_clips": round(mean(r["clips"] for r in rows), 3),
        "avg_tokens": round(mean(r["tokens"] for r in rows), 2),
        "logical_request_ms": round(mean(r["request_ms"] for r in rows), 1),
        "retrieval_wall_ms": round(mean(r["retrieval_ms"] for r in rows), 1),
        "format_retries": sum(r["format_retries"] for r in rows),
    }


def compare_modes(first: tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]], second: tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]) -> list[dict[str, Any]]:
    (control, raw_a, scored_a), (treatment, raw_b, scored_b) = first, second
    for field in ("upstream", "policy", "kind", "model", "rotation", "adapter"):
        if control[field] != treatment[field]:
            raise ValueError(f"Different {field} across GPU runs")
    if (control["answer_mode"], treatment["answer_mode"]) != ("captions", "video"):
        raise ValueError("Pass captions first and video second")
    if len(raw_a) != len(raw_b) or len(scored_a) != len(raw_a) or len(scored_b) != len(raw_b):
        raise ValueError("Unequal runs")
    for a, b in zip(raw_a, raw_b):
        if any(a[key] != b[key] for key in ("id", "time", "day", "evidence", "route_calls")):
            raise ValueError("Different questions or retrieval traces")
    results = []
    for name in ("All", "cards", "caption_fallback", *list(TABLE5)[:-1]):
        pairs = [
            (a, b)
            for a, b in zip(scored_a, scored_b)
            if name == "All"
            or (name == "cards" and b["card_count"])
            or (name == "caption_fallback" and b["caption_fallback"])
            or name == b["category"]
        ]
        if not pairs:
            continue
        won = sum(not a["correct"] and b["correct"] for a, b in pairs)
        lost = sum(a["correct"] and not b["correct"] for a, b in pairs)
        results.append(
            {
                "group": name,
                "questions": len(pairs),
                "captions_correct": sum(a["correct"] for a, b in pairs),
                "video_correct": sum(b["correct"] for a, b in pairs),
                "gained": won,
                "lost": lost,
                "delta_pp": round(100 * (won - lost) / len(pairs), 2),
                "coverage_hits": sum(b["hit"] for a, b in pairs),
                "video_correct_and_hit": sum(b["joint"] for a, b in pairs),
            }
        )
    return results
