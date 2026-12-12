"""Offline comparison of the Jake event policies against the matched mix control."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from compare_egolifeqa import BASE, paired, save
from download_egolifeqa import EXPECTED, QA
from score_egolifeqa import (
    ROOT,
    load_clips,
    public_query,
    score,
    spans_hit,
    target_points,
)

from egomemory.egolifeqa import eligible
from egomemory.jake_events import POLICIES, VERSION, window_prefix
from egomemory.official_egorag import DEEPSEEK, REVISION, digest

LABELS = {
    "mix": "Cue + clip",
    "clock": "Time cues",
    "events": "Time + spread",
    "event_terms": "Time + spread + terms",
    "window": "Cutoff only",
    "event_window": "Cutoff + time + spread",
    "window_terms": "All + terms",
    "event_soft": "Soft cutoff + time + spread",
}


def read_run(path, policy, index, model=None, rotation=0):
    meta = json.loads((path / "run.json").read_bytes())
    if (
        meta["upstream"] != REVISION
        or meta["count"] != 500
        or meta["kind"] != "both"
        or meta["policy"] != policy
        or meta["model"] != model
        or meta["rotation"] != rotation
        or any(meta["index"][k] != index[k] for k in ("fingerprint", "ids", "revision"))
        or (policy in POLICIES and meta["extension"] != VERSION)
    ):
        raise ValueError(f"Inconsistent metadata in {path}")
    rows = list(map(json.loads, (path / "predictions.jsonl").read_bytes().splitlines()))
    if (
        len(rows) != 500
        or len({r["id"] for r in rows}) != 500
        or any(
            r["policy"] != policy
            or r.get("model") != model
            or r.get("rotation", 0) != rotation
            or len(r["evidence"]) != 3
            for r in rows
        )
    ):
        raise ValueError(f"Incomplete or mixed results in {path}")
    return {r["id"]: r for r in rows}


def check_qa(retrieved, answers):
    if set(retrieved) != set(answers):
        raise ValueError("Unequal ID sets")
    for key, r in answers.items():
        if r["evidence"] != retrieved[key]["evidence"]:
            raise ValueError(f"Changed candidates at {key}")


def evidence(row):
    return tuple(e["id"] for e in row["evidence"])


def describe(data, keys):
    part = [data[k] for k in keys]
    return {
        "n": len(keys),
        **{
            f: sum(r[f] for r in part)
            for f in ("day_hit", "hour_hit", "hit", "all_hit", "points_found", "points")
        },
        **{
            f: sum(r[f] for r in part) if part[0]["answered"] else None
            for f in ("correct", "joint")
        },
    }


def subset(data, ids):
    return {k: data[k] for k in ids}


def compare(out, raw, scored, subgroups):
    summary = []
    for key, run in scored.items():
        for group, ids in subgroups.items():
            summary.append({"method": key, "group": group, **describe(run, ids)})
    save(out / "groups.csv", summary)
    comparisons = []
    for prior, key, fields in (
        ("mix", "event_window", ("hit", "all_hit")),
        ("mix", "window_terms", ("hit",)),
        ("old", "new", ("correct", "joint")),
        ("old_rotate", "new_rotate", ("correct", "joint")),
    ):
        for field in fields:
            for group, ids in subgroups.items():
                comparisons.append(
                    {
                        "from": prior,
                        "to": key,
                        "field": field,
                        "group": group,
                        **paired(
                            subset(scored[prior], ids), subset(scored[key], ids), field
                        ),
                    }
                )
    save(out / "paired.csv", comparisons)

    stability = []
    for key in ["old", "new"]:
        pairs = [(row, raw[key + "_rotate"][i]) for i, row in raw[key].items()]
        stability.append(
            {
                "method": key,
                "n": len(pairs),
                "unchanged": sum(
                    a["predicted"] == b["predicted"] and a["predicted"] != "INVALID"
                    for a, b in pairs
                ),
                "correct_both": sum(
                    s["correct"] and scored[key + "_rotate"][i]["correct"]
                    for i, s in scored[key].items()
                ),
                "tokens": sum(r["tokens"] for r in scored[key].values()),
                "cached": sum(
                    r["answer_calls"][0]["cached"] for r in raw[key].values()
                ),
                "new_tokens": sum(
                    r["answer_calls"][0]["tokens"]
                    for r in raw[key].values()
                    if not r["answer_calls"][0]["cached"]
                ),
            }
        )
    save(out / "stability.csv", stability)
    return stability


def plot(out, scored, stability):
    fig, (left, right) = plt.subplots(1, 2, figsize=(12.6, 5.0), layout="constrained")
    fig.suptitle(
        "EgoLifeQA    /    Jake   •   500 questions    /    Public captions",
        fontweight="bold",
        size=14,
    )
    left.set_title("Strict time hit in three clips", loc="left", weight="bold", pad=15)
    right.set_title("Same DeepSeek answerer", loc="left", weight="bold", pad=15)
    for ax in (left, right):
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=7)
        ax.set_xticks([])
        ax.invert_yaxis()
    for y, name in enumerate(LABELS):
        hit = sum(r["hit"] for r in scored[name].values())
        color = {"mix": "#496c95", "event_window": "#00836b"}.get(name, "#b4c4d3")
        left.barh(y, hit, height=0.61, color=color)
        left.text(hit + 2, y, f"{hit}/500", va="center", size=9)
    left.set(
        yticks=range(len(LABELS)), yticklabels=list(LABELS.values()), xlim=(0, 164)
    )
    names = [
        "Correct",
        "Correct and hit",
        "Correct both orders",
        "Same choice both orders",
    ]
    for j, (model, title) in enumerate(
        [("old", "Cue + clip"), ("new", "Cutoff + time + spread")]
    ):
        counts = [
            sum(x[f] for x in scored[model].values()) for f in ("correct", "joint")
        ]
        counts.extend(stability[j][f] for f in ("correct_both", "unchanged"))
        ys = np.arange(len(names)) + 0.26 * (j - 0.5)
        right.barh(
            ys, counts, height=0.225, color=("#496c95", "#00836b")[j], label=title
        )
        for v, y in zip(counts, ys):
            right.text(v + 5, y, f"{v / 5:.1f}%", va="center", size=9)
    right.set(yticks=range(len(names)), yticklabels=names, xlim=(0, 460))
    right.legend(
        ncol=2, loc="upper left", bbox_to_anchor=(0, 0), frameon=False, fontsize=9
    )
    fig.savefig(out / "outcomes.png", dpi=145)
    plt.close(fig)


def stage_audit(gold, clips, raw):
    """Upper bounds inside routed buckets. Never used for retrieval."""
    from egomemory.jake_events import WINDOW

    by_second = {}
    for c in clips:
        if c["cues"]:
            for t in range(c["start"], c["end"]):
                key = (c["day"], t)
                if key in by_second:
                    raise ValueError("Non-disjoint time grid")
                by_second[key] = c
    counts = Counter()
    for i, g in gold.items():
        q = public_query(g)
        pts = target_points(g["target_time"])
        found = [by_second.get(pt) for pt in pts]
        complete = [c for c in found if c and eligible(c, q)]
        valid = [k for k, c in enumerate(clips) if c["cues"] and eligible(c, q)]
        bounded, _ = window_prefix(q, clips, valid)
        allowed = {clips[k]["id"] for k in bounded}
        for name in LABELS:
            row = raw[name][i]
            if row["fallback"]:
                raise ValueError("An expanded search needs a separate routing trace")
            scoped = [c for c in complete if name not in WINDOW or c["id"] in allowed]
            date = [c for c in scoped if c["day"] in row["days"]]
            hour = [c for c in date if [c["day"], c["start"] // 3600] in row["hours"]]
            selected = [c for c in hour if c["id"] in evidence(row)]
            for stage, items in (
                ("eligible", complete),
                ("window", scoped),
                ("day", date),
                ("hour", hour),
                ("top3", selected),
            ):
                for group in ("All", "multiple" if len(pts) > 1 else "single"):
                    key = (name, group, stage)
                    counts[key, "n"] += 1
                    counts[key, "any"] += int(bool(items))
                    counts[key, "full_possible"] += int(
                        len(items) == len(pts) and len({c["id"] for c in items}) <= 3
                    )
                    counts[key, "points"] += len(items)
    return [
        {
            "method": name,
            "group": group,
            "stage": stage,
            **{
                metric: counts[(name, group, stage), metric]
                for metric in ("n", "any", "full_possible", "points")
            },
        }
        for name in LABELS
        for group in ("All", "single", "multiple")
        for stage in ("eligible", "window", "day", "hour", "top3")
    ]


def plot_stages(out, stages):
    labels = [
        "Eligible history",
        "Search window",
        "Selected days",
        "Selected hours",
        "Returned clips",
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), layout="constrained")
    for ax, group, metric, title in [
        (axes[0], "All", "any", "Any annotated instant   /   500 questions"),
        (
            axes[1],
            "multiple",
            "full_possible",
            "All annotated instants   /   48 questions",
        ),
    ]:
        counts = [
            r[metric]
            for r in stages
            if r["method"] == "event_window" and r["group"] == group
        ]
        y = np.arange(len(labels))
        bars = ax.barh(
            y,
            counts,
            color=["#b1c7d6", "#9ebcd0", "#719bb7", "#496c95", "#00836b"],
            height=0.62,
        )
        ax.bar_label(bars, padding=6, weight="bold")
        ax.set(yticks=y, yticklabels=labels, xticks=[], xlim=(0, counts[0] * 1.19))
        ax.invert_yaxis()
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=8)
        ax.set_title(title, loc="left", pad=10, weight="bold", size=11)
    fig.suptitle(
        "Where does evidence drop out?   •   M2+   /   Top-3",
        size=14,
        fontweight="bold",
    )
    fig.savefig(out / "stages.png", dpi=145)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT / ".official-cache/jake")
    p.add_argument("--runs", type=Path, default=BASE.parent / "jake_events")
    args = p.parse_args()
    inv = json.loads((args.root / "inventory.json").read_bytes())
    content = (args.root / QA).read_bytes()
    if (
        digest(inv) != EXPECTED
        or hashlib.sha256(content).hexdigest() != inv["sha256"][QA]
    ):
        raise ValueError("Incorrect evaluation revision")
    gold = {str(g["ID"]): g for g in json.loads(content)}
    clips = load_clips(args.root)
    table = {c["id"]: c for c in clips}
    index = json.loads((args.root / "index_both.json").read_bytes())
    raw = {"mix": read_run(BASE / "mix", "mix", index)}
    for key in POLICIES:
        raw[key] = read_run(args.runs / key, key, index)
    for name, path, policy in [
        ("old", BASE, "mix"),
        ("new", args.runs, "event_window"),
    ]:
        for suffix, folder, rotate in [
            ("", "mix_deepseek" if name == "old" else "event_deepseek", 0),
            ("_rotate", "rotate_deepseek", 1),
        ]:
            run = read_run(path / folder, policy, index, DEEPSEEK, rotate)
            check_qa(raw[policy], run)
            raw[name + suffix] = run
    scored = {}
    for name, rows in raw.items():
        if set(rows) != set(gold):
            raise ValueError("Wrong question IDs")
        scored[name] = {}
        for i, r in rows.items():
            s = score(gold[i], r, table, "both")
            pts = target_points(gold[i]["target_time"])
            scored[name][i] = dict(
                s, points_found=sum(spans_hit(r["evidence"], pts)), points=len(pts)
            )
    out = args.runs / "comparison"
    out.mkdir(parents=True, exist_ok=True)
    changes = Counter()
    sources = Counter()
    windows = []
    for i, g in gold.items():
        a, b = evidence(raw["mix"][i]), evidence(raw["event_window"][i])
        changes[
            "same" if a == b else "order_only" if set(a) == set(b) else "different"
        ] += 1
        sources.update(b)
        q = public_query(g)
        valid = [k for k, c in enumerate(clips) if c["cues"] and eligible(c, q)]
        prefix, rule = window_prefix(q, clips, valid)
        allowed = {clips[k]["id"] for k in prefix}
        if (
            not set(b) <= allowed
            or rule != raw["event_window"][i]["evidence"][0]["window"]
        ):
            raise ValueError("Window violation")
        pts = target_points(g["target_time"])
        pre = spans_hit([clips[k] for k in valid], pts)
        post = spans_hit([clips[k] for k in prefix], pts)
        windows.append((rule, sum(pre) - sum(post), int(any(pre) and not any(post))))
    save(
        out / "windows.csv",
        [
            {
                "rule": key,
                "n": sum(k == key for k, _, _ in windows),
                "points_excluded": sum(n for k, n, _ in windows if k == key),
                "questions_left_without_targets": sum(
                    n for k, _, n in windows if k == key
                ),
            }
            for key in sorted({k for k, _, _ in windows})
        ],
    )
    save(out / "changes.csv", [{**changes, "sources": len(sources)}])
    stages = stage_audit(gold, clips, raw)
    for row in stages:
        if row["stage"] == "top3" and row["group"] == "All":
            run = scored[row["method"]]
            if row["any"] != sum(x["hit"] for x in run.values()) or row[
                "full_possible"
            ] != sum(x["all_hit"] for x in run.values()):
                raise ValueError("Stage audit disagrees with independent scoring")
    save(out / "stages.csv", stages)
    plot_stages(out, stages)
    subgroups = {
        "All": list(gold),
        "D1-D4": [k for k, r in raw["mix"].items() if r["day"] <= 4],
        "D5-D7": [k for k, r in raw["mix"].items() if r["day"] > 4],
        "single": [k for k, r in scored["mix"].items() if not r["multiple"]],
        **{
            f: [k for k, r in scored["mix"].items() if r[f]]
            for f in ("multiple", "last", "cross_day")
        },
    }
    stability = compare(out, raw, scored, subgroups)
    plot(out, scored, stability)
    print("Checked", len(raw), "runs and paired predictions")


if __name__ == "__main__":
    main()
