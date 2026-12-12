"""Offline-only scorer for the 500 Jake questions. No model or API calls."""

import argparse
import csv
import hashlib
import json
import math
import re
import sys
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from download_egolifeqa import EXPECTED

from egomemory.egolifeqa import (
    caption,
    day_number,
    eligible,
    load_clips,
    public_query,
    seconds,
)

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


def target_points(target):
    day = day_number(target["date"])
    if "time_list" in target:
        values = [(day, t) for t in target["time_list"]]
    else:
        value = target["time"]
        if not re.fullmatch(r"\d{8}(?:DAY[1-7]_\d{8})*", value, re.IGNORECASE):
            raise ValueError(f"Unexpected time encoding {value}")
        values = [(day, value[:8])]
        values.extend(
            (int(d), t)
            for d, t in re.findall(r"DAY([1-7])_(\d{8})", value[8:], re.IGNORECASE)
        )
    return sorted({(d, seconds(t)) for d, t in values})


def age_bucket(age):
    return (
        "<2h"
        if age < 7200
        else "2-6h"
        if age < 21600
        else "6-24h"
        if age < 86400
        else ">=24h"
    )


def spans_hit(items, points):
    return [
        any(e["day"] == day and e["start"] <= t < e["end"] for e in items)
        for day, t in points
    ]


def nearest_second(items, points):
    """Minimum distance to an included integer second of any [start, end) clip."""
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


def score(record, pred, table, kind):
    q = public_query(record)
    if (pred["id"], pred["day"], pred["time"]) != (q.id, q.day, q.time):
        raise ValueError("Prediction and question mismatch")
    evidence = pred["evidence"]
    if len(evidence) > 3 or len({e["id"] for e in evidence}) != len(evidence):
        raise ValueError("Top-3 violated")
    for e in evidence:
        c = table[e["id"]]
        if (
            not eligible(c, q)
            or not caption(c, kind)
            or any(e[k] != c[k] for k in ("day", "start", "end", "source"))
        ):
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
    answer = pred_letter == record["answer"] if pred_letter else None
    calls = pred["route_calls"] + pred.get("answer_calls", [])
    return {
        "id": q.id,
        "category": record["type"],
        "age": age_bucket(age),
        "multiple": len(pts) > 1,
        "cross_day": any(d < q.day for d, t in pts),
        "last": record["last_time"],
        "audio": record["need_audio"],
        "identity": record["need_name"],
        "answered": answer is not None,
        "correct": answer,
        "hit": any(hits),
        "distance": nearest_second(evidence, pts),
        "all_hit": all(hits),
        "invalid": pred_letter == "INVALID",
        "strict": pred.get("strict_format", False),
        "joint": answer and any(hits),
        "fallback": pred["fallback"],
        "clips": len(evidence),
        "day_hit": any(e["day"] == d for d, t in pts for e in evidence),
        "hour_hit": any(
            e["day"] == d and e["start"] // 3600 == t // 3600
            for d, t in pts
            for e in evidence
        ),
        "tokens": sum(c["tokens"] for c in calls),
        "request_ms": sum(c["ms"] for c in calls),
        "retrieval_ms": pred["retrieval_ms"],
        "format_retries": sum(c.get("format_retry", False) for c in calls),
    }


def summarize(rows, name, reference=None):
    n = len(rows)
    answered = all(r["answered"] for r in rows)
    if not n or answered != any(r["answered"] for r in rows):
        raise ValueError("Empty or inconsistent evaluation")
    correct = sum(r["correct"] for r in rows) if answered else None
    rate = correct / n if answered else None
    lo, hi = None, None
    if answered:
        z = 1.96
        center = (rate + z * z / (2 * n)) / (1 + z * z / n)
        width = (
            z * math.sqrt(rate * (1 - rate) / n + z * z / (4 * n * n)) / (1 + z * z / n)
        )
        lo, hi = round(100 * (center - width), 2), round(100 * (center + width), 2)
    strict_count = sum(r["strict"] and r["correct"] for r in rows) if answered else None
    return {
        "group": name,
        "n": n,
        "correct": correct,
        "accuracy_pct": round(100 * rate, 2) if answered else None,
        "strict_correct": strict_count,
        "invalid": sum(r["invalid"] for r in rows),
        "strict_responses": sum(r["strict"] for r in rows) if answered else None,
        "temporal_valid": sum(
            r["clips"] > 0 for r in rows
        ),  # invalid spans abort score()
        "wilson95_low": lo,
        "wilson95_high": hi,
        "paper_pct": reference,
        "delta_pp": round(rate * 100 - reference, 2)
        if answered and reference is not None
        else None,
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


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT / ".official-cache/jake")
    p.add_argument(
        "--annotations",
        type=Path,
        help="Separate reference directory for model-only evaluation",
    )
    p.add_argument("runs", nargs="+", type=Path)
    args = p.parse_args()
    annotations = (args.annotations or args.root) / "EgoLifeQA/EgoLifeQA_A1_JAKE.json"
    inventory = json.loads((args.root / "inventory.json").read_bytes())
    if (
        hashlib.sha256(json.dumps(inventory, sort_keys=True).encode()).hexdigest()
        != EXPECTED
    ):
        raise ValueError("Unrecognized public dataset inventory")
    if (
        hashlib.sha256(annotations.read_bytes()).hexdigest()
        != inventory["sha256"]["EgoLifeQA/EgoLifeQA_A1_JAKE.json"]
    ):
        raise ValueError("Mismatched scoring data")
    gold = {str(g["ID"]): g for g in json.loads(annotations.read_bytes())}
    table = {c["id"]: c for c in load_clips(args.root)}
    for path in args.runs:
        meta = json.loads((path / "run.json").read_bytes())
        expected_index = json.loads(
            (args.root / f"index_{meta['kind']}.json").read_bytes()
        )
        for field in (
            "encoder",
            "revision",
            "fingerprint",
            "ids",
            "kind",
            "n",
            "queries",
        ):
            if meta["index"][field] != expected_index[field]:
                raise ValueError(
                    f"Wrong index {field}. Score against the bank used at inference."
                )
        preds = [
            json.loads(s)
            for s in (path / "predictions.jsonl")
            .read_text(encoding="utf8")
            .splitlines()
        ]
        if (
            len(gold) != 500
            or len(preds) != 500
            or {r["id"] for r in preds} != set(gold)
        ):
            raise ValueError("Partial, duplicate or mismatched evaluation")
        if meta["count"] != 500 or any(
            row["policy"] != meta["policy"]
            or row.get("model") != meta["model"]
            or row.get("rotation", 0) != meta["rotation"]
            for row in preds
        ):
            raise ValueError("Mixed experiment")
        rows = [score(gold[r["id"]], r, table, meta["kind"]) for r in preds]
        results = [summarize(rows, "All", TABLE5["All"])]
        for key, mapping in [("category", TABLE5), ("age", TABLE6)]:
            for value, ref in mapping.items():
                if value != "All":
                    results.append(
                        summarize([r for r in rows if r[key] == value], value, ref)
                    )
        for key in ("multiple", "cross_day", "last", "audio", "identity"):
            results.append(summarize([r for r in rows if r[key]], key))
        if (
            meta["policy"] != "prior"
            and not (args.root / "caption_config.json").exists()
        ):
            results.append(
                summarize(rows, "Table7_source_reference", TABLE7[meta["kind"]])
            )
        with (path / "metrics.csv").open("w", encoding="utf8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=results[0])
            writer.writeheader()
            writer.writerows(results)
        print(path.name, results[0])


if __name__ == "__main__":
    main()
