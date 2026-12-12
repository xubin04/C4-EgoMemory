"""Question-only, causal Jake retrieval. Only this module sees the encoded public bank."""

from __future__ import annotations

import json
import time
from collections import defaultdict

import numpy as np

from .egolifeqa import caption, eligible, load_clips, read_public, seconds, stamp
from .jake_events import (
    POLICIES,
    TERMS,
    WINDOW,
    intent,
    rank_events,
    soft_penalty,
    time_weights,
    window_prefix,
)
from .official_egorag import Calls, digest


def normalize(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9)


def text_columns(clips, queries, kind, encoder):
    docs = [caption(c, kind, english=encoder == "openclip") for c in clips]
    if encoder == "openclip":
        return docs, docs + [q.question for q in queries]
    texts = docs + [
        "为这个句子生成表示以用于检索相关文章：" + q.chinese for q in queries
    ]
    if kind == "both":
        texts += [caption(c, k) for k in ("visual", "audio") for c in clips]
    return docs, texts


def load_index(root, kind):
    queries = read_public(root / "public.jsonl")
    clips = load_clips(root)
    vec = np.load(root / f"index_{kind}.npy", allow_pickle=False)
    meta = json.loads((root / f"index_{kind}.json").read_bytes())
    docs, texts = text_columns(clips, queries, kind, meta["encoder"])
    if (
        meta["fingerprint"] != digest(texts)
        or meta["ids"] != digest([c["id"] for c in clips])
        or len(vec) != len(texts)
        or not np.isfinite(vec).all()
    ):
        raise ValueError("Run index_egolifeqa.py for this version of the bank")
    n = len(clips)
    x, y = vec[:n], vec[n : n + len(queries)]
    if kind == "both" and meta["encoder"] != "openclip":
        # Equal total weight to the full timeline and the two separate streams.
        visual, audio = np.split(vec[n + len(queries) :], 2)
        x = normalize(2 * x + visual + audio)
    return clips, queries, docs, x, y


def group_by(indices, key):
    groups = defaultdict(list)
    for i in indices:
        groups[key(i)].append(i)
    return groups


def route(clips, valid, scores, top_days=2, top_hours=3):
    """Extractive summaries from the three strongest distinct clips per bucket."""

    def top(groups, count):
        def value(pair):
            group = pair[1]
            best = sorted((scores[i] for i in group), reverse=True)[:3]
            return 0.7 * best[0] + 0.3 * sum(best) / len(best)

        return dict(sorted(groups.items(), key=value, reverse=True)[:count])

    days = top(group_by(valid, lambda i: clips[i]["day"]), top_days)
    hours = top(
        group_by(
            [i for g in days.values() for i in g],
            lambda i: (clips[i]["day"], clips[i]["start"] // 3600),
        ),
        top_hours,
    )
    return [i for g in hours.values() for i in g], list(days), list(hours)


def route_summaries(q, clips, docs, valid, scores):
    def summary(indices, day):
        best = sorted(indices, key=lambda i: -scores[i])[:3]
        excerpts = [f"{stamp(clips[i]['start'])} {docs[i][:130]}" for i in best]
        return {
            "date": day,
            "start_time": int(stamp(min(clips[i]["start"] for i in indices))),
            "end_time": int(stamp(max(clips[i]["end"] for i in indices))),
            "generated_text": "\n".join(excerpts),
        }

    days = group_by(valid, lambda i: clips[i]["day"])
    hours = group_by(valid, lambda i: (clips[i]["day"], clips[i]["start"] // 3600))
    day_docs = [summary(g, d) for d, g in days.items() if d < q.day]
    hour_docs = [summary(g, d) for (d, _), g in hours.items()]
    # A gap since the last completed clip contributes no new data.
    if hour_docs[-1]["date"] != q.day:
        hour_docs.append(
            {
                "date": q.day,
                "start_time": int(q.time),
                "end_time": int(q.time),
                "generated_text": "",
            }
        )
    else:
        hour_docs[-1]["end_time"] = int(q.time)
    return days, hour_docs, day_docs


def agent_route(agent, q, clips, docs, valid, scores, calls, diary=None):
    """Official two-step routing over bounded query-dependent extractive summaries."""
    days, hour_docs, day_docs = route_summaries(q, clips, docs, valid, scores)
    if diary:
        from .jake_diary import causal_documents

        hour_docs, day_docs = causal_documents(q, valid, clips, docs, diary)
    with calls.bind():
        try:
            day, start, end = agent.get_range(
                q.question, f"DAY{q.day}", q.time, hour_docs, day_docs
            )
        except IndexError:
            return [], [], []
    chosen = [
        i
        for i in days.get(day, [])
        if int(stamp(clips[i]["start"])) >= start and int(stamp(clips[i]["end"])) <= end
    ]
    return chosen, [day], [[day, start, end]]


class ArrayView:
    """Expose the pre-filtered batch to the unmodified upstream cosine scorer."""

    def __init__(self, clips, docs, vectors, query, indices):
        self._collection = self
        self.indices = indices
        self.vectors = vectors
        self.clips, self.docs, self.query = clips, docs, query

    def get(self, *, where, include):
        if where != {"scope": "already_filtered"}:
            raise ValueError("Unexpected collection scope")
        return {
            "ids": [self.clips[i]["id"] for i in self.indices],
            "documents": [self.docs[i] for i in self.indices],
            "embeddings": self.vectors[self.indices],
            "metadatas": [{"index": i} for i in self.indices],
        }

    def embedding_function(self, texts):
        return self.query[None, :]


class CuePool:
    """Score cues only inside the eligible prefix. Never rank partial clips."""

    def __init__(self, root, clips):
        meta = json.loads((root / "cues.json").read_bytes())
        self.matrix = np.load(root / "cues.npy", allow_pickle=False, mmap_mode="r")
        seq = [cue["text"] for c in clips for cue in c["cues"]]
        if meta["fingerprint"] != digest(seq) or len(self.matrix) != len(seq):
            raise ValueError("Mismatched cue data")
        if [(c["day"], c["end"]) for c in clips] != sorted(
            (c["day"], c["end"]) for c in clips
        ):
            raise ValueError("Unsorted clips")
        self.offsets = np.cumsum([0] + [len(c["cues"]) for c in clips])

    def best(self, valid, query):
        starts = self.offsets[valid]
        end = self.offsets[valid[-1] + 1]
        if not np.array_equal(
            np.flatnonzero(np.diff(self.offsets[: valid[-1] + 2])), valid
        ):
            raise ValueError("Expected a contiguous prefix ignoring empty clips")
        values = self.matrix[:end] @ query
        stop = np.r_[starts[1:], end]
        best = [a + np.argmax(values[a:b]) for a, b in zip(starts, stop)]
        return self.matrix[best], np.asarray(best) - starts


def retrieve_one(
    module,
    bank,
    qi,
    policy,
    api,
    model,
    encoder=None,
    cues=None,
    diary=None,
    terms=None,
):
    clips, queries, docs, x, y = bank
    q = queries[qi]
    start = time.perf_counter()
    calls = Calls(api, model)
    cutoff = (q.day, seconds(q.time))
    valid = [
        i for i, c in enumerate(clips) if docs[i] and (c["day"], c["end"]) <= cutoff
    ]
    days, hours, fallback = [], [], False
    matched = {}
    event = policy in POLICIES
    rule = None
    if valid and policy in WINDOW:
        valid, rule = window_prefix(q, clips, valid)
        fallback = rule == "sparse"
    if valid and policy in ("cue", "mix", *POLICIES):
        best, offsets = cues.best(valid, y[qi])
        x = x.copy()
        x[valid] = best if policy == "cue" else normalize(best + x[valid])
        matched = dict(zip(valid, offsets))
    if valid and policy in ("native", "paper3"):
        scores = np.full(len(clips), -np.inf)
        scores[valid] = x[valid] @ y[qi]
        selected, days, hours, fallback = native_route(
            module,
            q,
            clips,
            docs,
            x,
            valid,
            scores,
            calls,
            encoder,
            diary,
            paper3=policy == "paper3",
        )
    elif not valid:
        selected = []
    else:
        scores = np.full(len(clips), -np.inf)
        scores[valid] = x[valid] @ y[qi]
        if event:
            profile = intent(q)
            adjusted = scores.copy()
            if policy != "window":
                adjusted[valid] += time_weights(q, clips, valid, profile)
            if policy == "event_soft":
                adjusted[valid] += soft_penalty(q, clips, valid, profile)
            if policy in TERMS:
                adjusted[valid] += terms.weights(q, valid)
            indices, days, hours = route(clips, valid, adjusted)
        elif policy == "agent":
            indices, days, hours = agent_route(
                module.RagAgent(), q, clips, docs, valid, scores, calls, diary
            )
            fallback = not indices
        elif policy == "flat":
            indices = valid
        elif policy in ("hierarchy", "cue", "mix"):
            indices = []
        else:
            raise ValueError(policy)
        if not indices:
            indices, days, hours = route(clips, valid, scores)
        if len(indices) < 3:
            fallback = True
            indices = list(
                dict.fromkeys(indices + sorted(valid, key=lambda i: -scores[i])[:3])
            )
        view = ArrayView(clips, docs, x, y[qi], indices)
        result = module.Chroma.custom_query(
            view,
            query_texts=[q.question],
            n_results=len(indices) if event else 3,
            where={"scope": "already_filtered"},
            filter_first=True,
        )
        selected = [m["index"] for m in result["metadatas"]]
        if event:
            # Retain upstream cosine as the final relevance component.
            for i, distance in zip(selected, result["distances"]):
                adjusted[i] += (1.0 - float(distance)) - scores[i]
            selected = rank_events(
                clips,
                selected,
                adjusted,
                policy not in ("clock", "window") and profile.repeat,
            )
    evidence = []
    for i in selected:
        c = clips[i]
        if not eligible(c, q):
            raise ValueError("Future evidence")
        evidence.append(
            {
                "id": c["id"],
                "day": c["day"],
                "start": c["start"],
                "end": c["end"],
                "score": float(scores[i]),
                "source": c["source"],
            }
        )
        if i in matched:
            cue = c["cues"][matched[i]]
            evidence[-1].update(
                cue=cue["cue"], kind=cue["kind"], cue_end_ms=cue["end_ms"]
            )
        if event:
            evidence[-1]["adjusted"] = float(adjusted[i])
            if rule:
                evidence[-1]["window"] = rule
    return {
        "id": q.id,
        "day": q.day,
        "time": q.time,
        "policy": policy,
        "fallback": fallback,
        "days": days,
        "hours": hours,
        "evidence": evidence,
        "route_calls": calls.log,
        "retrieval_ms": round((time.perf_counter() - start) * 1000, 2),
    }


def answer_one(module, q, row, table, api, model, rotate=0):
    """Use the upstream direct-caption answer prompt and original A-D parsing."""
    if (row["id"], row["day"], row["time"]) != (q.id, q.day, q.time):
        raise ValueError("Evidence belongs to a different query")
    captions = {}
    for n, e in enumerate(row["evidence"], 1):
        c, text = table[e["id"]]
        if not eligible(c, q) or any(
            c[k] != e[k] for k in ("source", "start", "end", "day")
        ):
            raise ValueError("Unsafe evidence")
        captions[f"video{n}"] = f"{c['id']}\n{text}"
    calls = Calls(api, model)
    calls.stage = "answer"
    order = "ABCD"[rotate:] + "ABCD"[:rotate]
    options = "\n".join(
        f"{k}. {q.choices['ABCD'.index(v)]}" for k, v in zip("ABCD", order)
    )
    with calls.bind():
        response, option = module.RagAgent().get_answer(
            q.question, f"DAY{q.day} {q.time}", options, [], captions
        )
    # Follow RagAgent's first isolated option parser, but also expose the strict rate.
    prediction = order["ABCD".index(option)] if option in tuple("ABCD") else "INVALID"
    return dict(
        **row,
        model=model,
        rotation=rotate,
        predicted=prediction,
        strict_format=response.strip() in tuple("ABCD"),
        answer_calls=calls.log,
    )


class NativeSearch:
    """Adapt a causally filtered OpenCLIP matrix to upstream RagAgent.query.

    Each native 30-second caption is one document. The last-time branch expects
    nested Chroma arrays, while upstream filter-first queries return flat arrays.
    """

    def __init__(self, module, clips, docs, vectors, valid, scores, encoder):
        self.module = module
        self.clips = clips
        self.docs = docs
        self.vectors = vectors
        self.valid = valid
        self.scores = scores
        self.encoder = encoder
        self.offered = {}
        self.repaired = False

    def custom_query(self, query_texts, n_results, where, filter_first=True):
        if filter_first:
            start, end, day = where["$and"]
            left, right = start["start_time"]["$gte"], end["end_time"]["$lte"]
            day = day["date"]["$eq"]
            candidates = [
                i
                for i in self.valid
                if self.clips[i]["day"] == day
                and int(stamp(self.clips[i]["start"])) >= left
                and int(stamp(self.clips[i]["end"])) <= right
            ]
        else:
            before, same = where["$or"]
            day = before["date"]["$lt"]
            end = same["$and"][0]["end_time"]["$lte"]
            candidates = [
                i
                for i in self.valid
                if (self.clips[i]["day"], int(stamp(self.clips[i]["end"])))
                <= (day, end)
            ]
        if not candidates:
            self.repaired = True
            candidates = self.valid
        vec = np.asarray(self.encoder(query_texts)[0])
        self.scores[self.valid] = self.vectors[self.valid] @ vec
        view = ArrayView(self.clips, self.docs, self.vectors, vec, candidates)
        ranked = self.module.Chroma.custom_query(
            view,
            query_texts=query_texts,
            n_results=n_results,
            where={"scope": "already_filtered"},
            filter_first=True,
        )
        indices = [m["index"] for m in ranked["metadatas"]]
        self.offered = {self.clips[i]["id"] + "_0": i for i in indices}
        ranked["ids"] = list(self.offered)
        ranked["metadatas"] = [self.metadata(i) for i in indices]
        return ranked if filter_first else {k: [v] for k, v in ranked.items()}

    def metadata(self, i):
        c = self.clips[i]
        return {
            "index": i,
            "date": c["day"],
            "start_time": int(stamp(c["start"])),
            "end_time": int(stamp(c["end"])),
            "video_path": c["source"],
        }

    def get_caption(self, id, n_result=1):
        if id not in self.offered:
            self.repaired = True
            id = next(iter(self.offered))
        i = self.offered[id]
        return {
            "documents": [self.docs[i]],
            "item": {
                "ids": [id],
                "documents": [self.docs[i]],
                "metadatas": [self.metadata(i)],
            },
        }


def native_route(
    module,
    q,
    clips,
    docs,
    x,
    valid,
    scores,
    calls,
    encoder,
    diary=None,
    *,
    paper3=False,
):
    if encoder is None:
        raise ValueError("Native retrieval requires OpenCLIP")
    db = NativeSearch(module, clips, docs, x, valid, scores, encoder)
    agent = module.RagAgent(database_t=db)
    item = dict(
        question=q.question,
        query_time={"date": f"DAY{q.day}", "time": q.time},
        **{f"choice_{k}": v for k, v in zip("abcd", q.choices)},
    )
    _, hours, days = route_summaries(q, clips, docs, valid, scores)
    if diary:
        from .jake_diary import causal_documents

        hours, days = causal_documents(q, valid, clips, docs, diary)
    last = not paper3 and (
        "last time" in q.question.lower() or "the last" in q.question.lower()
    )
    with calls.bind():
        if not last:
            import re

            calls.stage = "rewrite"
            prompt = (
                f"Question: {q.question} \nOptions: \n{q.prompt()}\n"
                f"Question Time: DAY{q.day} {q.time}\nOutput:"
            )
            text = calls(prompt, system_message=module.query_prompt)
            match = re.search(r"Keywords:\s*\[([^\]]+)\]", text)
            item["keywords"] = match.group(1).strip() if match else q.question
        calls.stage = "last" if last else "route"
        if paper3:
            # The paper fixes k=3 for all questions. The released query() instead
            # sends "last" questions through get_ids and returns just one clip.
            try:
                day, start, end = agent.get_range(
                    q.question, f"DAY{q.day}", q.time, hours, days
                )
            except (IndexError, ValueError):
                day, start, end = 0, 0, 0
            ranked = db.custom_query(
                [item["keywords"]],
                3,
                {
                    "$and": [
                        {"start_time": {"$gte": start}},
                        {"end_time": {"$lte": end}},
                        {"date": {"$eq": day}},
                    ]
                },
            )
            picks = [db.offered[key] for key in ranked["ids"]]
            if len(picks) < min(3, len(valid)):
                db.repaired = True
                for i in sorted(valid, key=lambda i: -scores[i]):
                    if i not in picks:
                        picks.append(i)
                    if len(picks) == 3:
                        break
            return (
                picks,
                [day] if day else [],
                [[day, start, end]] if day else [],
                db.repaired,
            )
        try:
            ranges, _, _ = agent.query(item, hours, days)
        except (IndexError, ValueError, UnboundLocalError):
            # Malformed date or range response. Do not swallow transport errors.
            best = sorted(valid, key=lambda i: -scores[i])[:3]
            return best, [], [], True
    result = ranges[0]
    selected = [db.offered[key] for key in result["docs"]["ids"]]
    bounds = result["query_range"]
    return (
        selected,
        ([bounds[0]] if bounds else []),
        ([bounds] if bounds else []),
        db.repaired,
    )
