"""Frozen Jake retrieval -> upstream video evidence -> local EgoGPT answer.

No paid API or annotation reader is used by this module.
"""

from __future__ import annotations

import copy
import json
import time
from dataclasses import asdict
from pathlib import Path

from .egolifeqa import eligible, load_clips, read_public, stamp
from .jake_retrieval import text_columns
from .official_egorag import REVISION, Calls, digest, write_json

PUBLIC_QUERIES = "f042dd8d0fd0b767b287b79e4433930352ab38e0fa2d327281f5f37e5d706242"
ADAPTER = "jake-egogpt-av-cards-v1"


def validate_selection(q, row, table):
    if (q.id, q.day, q.time) != (row["id"], row["day"], row["time"]):
        raise ValueError("Foreign question or query time")
    selected = row["evidence"]
    if not 1 <= len(selected) <= 3 or len({e["id"] for e in selected}) != len(selected):
        raise ValueError("Expected one to three distinct clips")
    for item in selected:
        plan, text = table[item["id"]]
        if (
            not text
            or not eligible(plan, q)
            or any(item[k] != plan[k] for k in ("day", "start", "end", "source"))
        ):
            raise ValueError("Unverified or future clip")
    return selected


def load_frozen(root, retrieval, plans, *, allow_preview=False):
    """Match a retrieval-only run against the ordered public projection and caption index."""
    meta = json.loads((retrieval / "run.json").read_bytes())
    if (
        meta["upstream"] != REVISION
        or meta["model"] is not None
        or meta["rotation"] != 0
        or not 1 <= meta["count"] <= 500
        or (meta["count"] != 500 and not allow_preview)
    ):
        raise ValueError("Expected complete retrieval-only input")
    queries = read_public(root / "public.jsonl")
    if digest([asdict(q) for q in queries]) != PUBLIC_QUERIES:
        raise ValueError("Public query fingerprint changed")
    clips = load_clips(root)
    if len(plans) != len(clips) or any(
        any(c[k] != p[k] for k in ("id", "day", "start", "end", "source"))
        for c, p in zip(clips, plans)
    ):
        raise ValueError("Media plan and caption bank differ")
    index = meta["index"]
    docs, texts = text_columns(clips, queries, meta["kind"], index["encoder"])
    if index["fingerprint"] != digest(texts) or index["ids"] != digest(
        [p["id"] for p in plans]
    ):
        raise ValueError("Retrieval index mismatch")
    table = {p["id"]: (p, text) for p, text in zip(plans, docs)}
    rows = [
        json.loads(x)
        for x in (retrieval / "predictions.jsonl").read_bytes().splitlines()
    ]
    if len(rows) != meta["count"]:
        raise ValueError("Partial retrieval file")
    allowed = {
        "id",
        "day",
        "time",
        "evidence",
        "policy",
        "days",
        "hours",
        "route_calls",
        "retrieval_ms",
        "fallback",
    }
    for q, row in zip(queries, rows):
        if set(row) - allowed or row["policy"] != meta["policy"]:
            raise ValueError("Use retrieval-only output without model answers")
        validate_selection(q, row, table)
    return meta, list(zip(queries, rows)), table


def source_id(plan):
    return f"DAY{plan['day']}_{stamp(plan['start'])}_{stamp(plan['end'])}"


class VideoCards:
    """Map absolute RagAgent HHMMSSFF inputs to a single verified native MP4."""

    def __init__(self, table, selected, generate):
        self.generate = generate
        self.by_id = {}
        self.by_path = {}
        self.reads = []
        for item in selected:
            plan, text = table[item["id"]]
            self.by_id[source_id(plan)] = text
            self.by_path[plan["source"]] = plan

    def get_caption(self, id, n_result=10):
        return {"documents": [self.by_id[id]]}

    def bounds(self):
        metadata = [
            {
                "date": p["day"],
                "video_path": p["source"],
                "start_time": int(stamp(p["start"])),
                "end_time": int(stamp(p["end"])),
            }
            for p in self.by_path.values()
        ]
        return [{"docs": {"ids": list(self.by_id), "metadatas": metadata}}]

    def inference_video(self, path, origin, start, end, prompt):
        plan = self.by_path[path]
        if (origin, start, end) != (
            int(Path(path).stem.split("_")[-1]),
            int(stamp(plan["start"])),
            int(stamp(plan["end"])),
        ):
            raise ValueError("Upstream requested an unexpected interval")
        text, trace = self.generate(plan, prompt)
        if not text.strip() or text.strip() == "error":
            raise ValueError("No model evidence response")
        self.reads.append(trace)
        return text


def answer_video(module, q, row, table, generate, answer_backend, model, mode):
    selected = validate_selection(q, row, table)
    reader = VideoCards(table, selected, generate)
    agent = module.RagAgent(model=reader, database_t=reader)
    if mode == "video":
        cards, captions = agent.extract_evidence(
            q.question, reader.bounds(), modality="video"
        )
        if len(reader.reads) != len(selected):
            raise ValueError("Incomplete video evidence reads")
    elif mode == "captions":
        cards = []
        # Match the pinned upstream fallback byte-for-byte, including its typo.
        captions = {}
        for n, e in enumerate(selected, 1):
            p, text = table[e["id"]]
            captions[f"video{n}"] = (
                f"\n            Video Time: It is DAY{p['day']}, "
                f"{int(stamp(p['start']))} to {int(stamp(p['end']))}."
                f"\n            Video Conetent: {text}\n            "
            )
    else:
        raise ValueError(mode)
    calls = Calls(answer_backend, model)
    calls.stage = "answer"
    with calls.bind():
        raw, option = agent.get_answer(
            q.question, f"DAY{q.day} {q.time}", q.prompt(), cards, captions
        )
    return dict(
        **row,
        model=model,
        rotation=0,
        strict_format=raw.strip() in tuple("ABCD"),
        predicted=option if option in tuple("ABCD") else "INVALID",
        answer_calls=calls.log,
        video_reads=reader.reads,
        card_ids=[c["time"] for c in cards],
        caption_fallback=(mode == "video" and not cards),
        answer_mode=mode,
    )


class LocalAnswer:
    """Expose only EgoGPT's text generation path to RagAgent.get_answer."""

    def __init__(self, model, template):
        self.model = model
        self.template = template

    def complete(self, model, system, prompt, limit, *, final=False):
        if not final:
            raise ValueError("Only local final generation is supported")
        import torch

        started = time.perf_counter()
        conv = copy.deepcopy(self.template)
        conv.system = "<|im_start|>system\n" + system
        conv.append_message(conv.roles[0], prompt)
        conv.append_message(conv.roles[1], None)
        tokenizer = self.model.tokenizer
        tokens = tokenizer(conv.get_prompt(), return_tensors="pt").input_ids.to(
            self.model.device
        )
        with torch.inference_mode():
            generated = self.model.model.generate(
                tokens,
                do_sample=False,
                max_new_tokens=min(16, limit),
                eos_token_id=tokenizer.eos_token_id,
            )
        text = tokenizer.batch_decode(generated, skip_special_tokens=True)[0].strip()
        if not text or text == "error":
            # Avoid the upstream random-choice branch.
            text = "NO_OPTION"
        n, m = tokens.shape[1], generated.shape[1]
        return {
            "text": text,
            "model": model,
            "request_id": digest([model, ADAPTER, system, prompt]),
            "ms": round((time.perf_counter() - started) * 1000),
            "tokens": n + m,
            "input_tokens": n,
            "output_tokens": m,
            "format_retry": False,
        }, False


def part_key(q, row, mode, model, bank):
    return digest([ADAPTER, REVISION, asdict(q), row, mode, model, bank])


def merge_parts(jobs, table, meta, output, mode, model):
    if len(jobs) != 500 or len({q.id for q, _ in jobs}) != 500:
        raise ValueError("500 unique questions are required")
    rows = []
    for q, row in jobs:
        key = part_key(q, row, mode, model, meta["index"]["fingerprint"])
        result = json.loads((output / "parts" / (key + ".json")).read_bytes())
        if (
            result.get("key") != key
            or result["model"] != model
            or result["answer_mode"] != mode
            or any(result[k] != v for k, v in row.items())
            or result["predicted"] not in ("A", "B", "C", "D", "INVALID")
        ):
            raise ValueError("Mismatched result shard")
        selected = validate_selection(q, result, table)
        verify_reads(selected, result["video_reads"], mode)
        rows.append(result)
    dest = output / "predictions.jsonl"
    temp = dest.with_suffix(".tmp")
    temp.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf8")
    temp.replace(dest)
    write_json(
        output / "run.json",
        dict(
            meta,
            model=model,
            answer_mode=mode,
            adapter=ADAPTER,
            retrieval_elapsed_s=meta.get("elapsed_s"),
            elapsed_s=None,
            caption_fallbacks=sum(r["caption_fallback"] for r in rows),
            video_calls=sum(len(r["video_reads"]) for r in rows),
            gpu_video_ms=sum(t["ms"] for r in rows for t in r["video_reads"]),
            generation_ms=sum(r["answer_calls"][0]["ms"] for r in rows),
        ),
    )


def verify_reads(selected, reads, mode):
    expected = selected if mode == "video" else []
    if len(reads) != len(expected):
        raise ValueError("Media trace count mismatch")
    for item, trace in zip(expected, reads):
        times = trace["frame_times"]
        if (
            trace["id"] != item["id"]
            or not times
            or len(times) != len(trace["frame_idx"])
            or len(trace["source_hash"]) != 64
            or not all(item["start"] - 1e-5 <= t < item["end"] for t in times)
            or not 0 < trace["samples"] <= 480000
        ):
            raise ValueError("Unsafe video trace")
