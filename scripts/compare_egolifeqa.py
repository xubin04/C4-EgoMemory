"""Paired benchmark audit. Operates on saved predictions, never calls a model."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import itertools
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np
from score_egolifeqa import (
    ROOT,
    TABLE5,
    TABLE6,
    eligible,
    load_clips,
    public_query,
    score,
    summarize,
    target_points,
)

BASE = ROOT / "results/egolifeqa/jake"
RETRIEVAL = {
    "audio_openclip": "OpenCLIP • transcript",
    "flat": "Flat • clip",
    "hierarchy": "Day/hour • clip",
    "cue": "Day/hour • cue",
    "mix": "Day/hour • cue + clip",
}
ANSWER = {
    "prior_qwen": "Qwen • no evidence",
    "agent_qwen": "Qwen • agent",
    "prior_deepseek": "DeepSeek • no evidence",
    "mix_deepseek": "DeepSeek • cue + clip",
}
COLORS = ["#8999ac", "#285f88", "#c3a57b", "#08876e"]


def paired(a, b, field):
    if set(a) != set(b):
        raise ValueError("Different question sets")
    won = sum(bool(b[k][field]) and not a[k][field] for k in a)
    lost = sum(bool(a[k][field]) and not b[k][field] for k in a)
    changed = won + lost
    p = min(
        1,
        2 * sum(math.comb(changed, j) for j in range(min(won, lost) + 1)) / 2**changed,
    )
    return {
        "gained": won,
        "lost": lost,
        "delta_pp": 100 * (won - lost) / len(a),
        "mcnemar_p": f"{p:.7g}",
    }


def save(path, records):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def coverage_ceiling(clips, records):
    """Offline diagnostic. Native clip intervals must be disjoint."""
    lookup = {}
    for c in clips:
        if c["cues"]:
            for sec in range(c["start"], c["end"]):
                key = c["day"], sec
                if key in lookup:
                    raise ValueError("Overlapping intervals")
                lookup[key] = c
    groups = Counter()
    for record in records:
        q = public_query(record)
        points = target_points(record["target_time"])
        found = [lookup.get(pt) for pt in points]
        usable = [c for c in found if c and eligible(c, q)]
        missing = len(usable) < len(points)
        required = len({c["id"] for c in usable})
        groups[(len(points) > 1, required, missing)] += 1
    return [
        {
            "multiple": multi,
            "available_distinct_clips": n,
            "missing_point": miss,
            "questions": count,
            "any_possible": n > 0,
            "all_possible": not miss and n <= 3,
        }
        for (multi, n, miss), count in sorted(groups.items())
    ]


def summary(root, paths, base):
    runs = {}
    clips = {c["id"]: c for c in load_clips(root)}
    gold = {
        str(r["ID"]): r
        for r in json.loads((root / "EgoLifeQA/EgoLifeQA_A1_JAKE.json").read_bytes())
    }
    for name in paths:
        meta = json.loads((base / name / "run.json").read_bytes())
        pred = [
            json.loads(line)
            for line in (base / name / "predictions.jsonl")
            .read_text(encoding="utf8")
            .splitlines()
        ]
        if len(pred) != 500 or {r["id"] for r in pred} != set(gold):
            raise ValueError(f"Incomplete {name}")
        if name in ("mix_deepseek", "rotate_deepseek"):
            frozen = [
                json.loads(line)
                for line in (base / "mix/predictions.jsonl")
                .read_text(encoding="utf8")
                .splitlines()
            ]
            for a, b in zip(pred, frozen):
                if a["id"] != b["id"] or [e["id"] for e in a["evidence"]] != [
                    e["id"] for e in b["evidence"]
                ]:
                    raise ValueError("Mix evidence changed between search and QA")
        runs[name] = {
            r["id"]: score(gold[r["id"]], r, clips, meta["kind"]) for r in pred
        }
    save(
        base / "comparison/ceiling.csv", coverage_ceiling(clips.values(), gold.values())
    )
    return runs


def retrieval_plot(out, runs):
    labels = list(RETRIEVAL.values())
    fig, ax = plt.subplots(figsize=(10.6, 4.7), layout="constrained")
    y = np.arange(len(labels))
    for delta, color, field, title in [
        (-0.23, "#a7bdce", "day_hit", "Target day"),
        (0, "#4b86ad", "hour_hit", "Target hour"),
        (0.23, "#007f70", "hit", "Target instant"),
    ]:
        data = [sum(r[field] for r in runs[name].values()) / 5 for name in RETRIEVAL]
        ax.barh(y + delta, data, height=0.20, color=color, label=title)
        for i, n in enumerate(data):
            ax.text(n + 1, i + delta, f"{n:.1f}%", va="center", size=9)
    ax.set(yticks=y, yticklabels=labels, xlim=(0, 100), xticks=[])
    ax.invert_yaxis()
    ax.set_title(
        "Jake • how closely do the three clips locate the event?",
        loc="left",
        weight="bold",
        pad=16,
    )
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=8)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 0), ncol=3, frameon=False)
    fig.savefig(out / "retrieval.png", dpi=160)
    plt.close(fig)


def answers_plot(out, runs):
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 6.4), layout="constrained")
    for ax, field, ref, title in [
        (axes[0], "category", TABLE5, "Question type"),
        (axes[1], "age", TABLE6, "Age of earliest annotated target"),
    ]:
        y = np.arange(len(ref))
        for j, (name, label) in enumerate(ANSWER.items()):
            color = COLORS[j]
            for i, key in enumerate(ref):
                rows = [
                    r for r in runs[name].values() if key == "All" or r[field] == key
                ]
                value = sum(r["correct"] for r in rows) / len(rows) * 100
                ax.barh(
                    i + 0.16 * (j - 2),
                    value,
                    height=0.14,
                    color=color,
                    label=label if i == 0 else None,
                )
                ax.text(
                    value + 0.7,
                    i + 0.16 * (j - 2),
                    f"{value:.1f}",
                    fontsize=8,
                    va="center",
                )
        ax.barh(
            y + 0.32,
            list(ref.values()),
            height=0.12,
            color="#303b49",
            label="Paper reference",
        )
        for i, value in enumerate(ref.values()):
            ax.text(value + 0.7, i + 0.32, f"{value:.1f}", fontsize=8, va="center")
        ax.set(yticks=y, yticklabels=list(ref), xlim=(0, 75), xticks=[0, 20, 40, 60])
        ax.set_title(title, weight="bold", loc="left", pad=9)
        ax.set_xlabel("Accuracy (%)")
        ax.invert_yaxis()
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.suptitle(
        "EgoLifeQA   /   500 questions     •     Public captions vs. no evidence",
        weight="bold",
    )
    fig.legend(handles, labels, ncol=5, loc="lower center", frameon=False, fontsize=9)
    fig.get_layout_engine().set(rect=(0, 0.08, 1, 0.9))
    fig.savefig(out / "answers.png", dpi=160)
    plt.close(fig)


def query_costs(out, base):
    """Measure logged response costs, including cache hits at their original durations."""
    stages = ("Day", "Hour", "Answer")
    stats = []
    for name in [*ANSWER, "rotate_deepseek"]:
        rows = list(
            map(
                json.loads,
                (base / name / "predictions.jsonl").read_bytes().splitlines(),
            )
        )
        if len(rows) != 500:
            raise ValueError("Expected 500 queries")
        data = []
        for row in rows:
            route, answers = row["route_calls"], row["answer_calls"]
            if len(answers) != 1 or len(route) != (2 if name == "agent_qwen" else 0):
                raise ValueError("Unexpected routing trace")
            data.append((route or [None, None]) + answers)
        stats_row = {"run": name}
        for key in ("tokens", "ms"):
            values = np.array([[c[key] if c else 0 for c in trace] for trace in data])
            for label, mean in zip(stages, values.mean(axis=0)):
                stats_row[f"{label.lower()}_mean_{key}"] = round(float(mean), 2)
            total = values.sum(axis=1)
            stats_row["total_" + key] = int(total.sum())
            stats_row["mean_" + key] = round(float(total.mean()), 2)
            stats_row["p95_" + key] = round(float(np.percentile(total, 95)), 2)
        stats_row["cached_calls"] = sum(
            c["cached"] for trace in data for c in trace if c
        )
        stats.append(stats_row)
    save(out / "costs.csv", stats)
    fig, axes = plt.subplots(
        1, 2, figsize=(11.8, 3.8), layout="constrained", sharey=True
    )
    for ax, key, divisor, title in [
        (axes[0], "tokens", 1, "Tokens per query"),
        (axes[1], "ms", 1000, "Summed request time per query (s)"),
    ]:
        y = np.arange(len(ANSWER))
        left = np.zeros(len(ANSWER))
        for label, color in zip(stages, ("#41698c", "#8eb9d2", "#00866d")):
            widths = (
                np.array([r[f"{label.lower()}_mean_{key}"] for r in stats[:-1]])
                / divisor
            )
            ax.barh(y, widths, left=left, height=0.54, color=color, label=label)
            left += widths
        for i, v in enumerate(left):
            ax.text(
                v + 0.018 * max(left),
                i,
                f"{v:,.0f}" if divisor == 1 else f"{v:.2f}",
                va="center",
            )
        ax.set(
            yticks=y,
            yticklabels=list(ANSWER.values()),
            xticks=[],
            xlim=(0, max(left) * 1.25),
        )
        ax.set_title(title, weight="bold", loc="left", pad=10)
        ax.tick_params(length=0, pad=8)
        ax.spines[:].set_visible(False)
    axes[0].invert_yaxis()
    axes[0].legend(ncol=3, loc="upper left", bbox_to_anchor=(0, 0), frameon=False)
    fig.savefig(out / "costs.png", dpi=160)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT / ".official-cache/jake")
    p.add_argument("--search-only", action="store_true")
    p.add_argument("--runs", type=Path, default=BASE)
    args = p.parse_args()
    base = args.runs
    out = base / "comparison"
    out.mkdir(exist_ok=True, parents=True)
    labels = (
        RETRIEVAL
        if args.search_only
        else {**RETRIEVAL, **ANSWER, "rotate_deepseek": "Rotated"}
    )
    runs = summary(args.root, labels, base)
    records, tests = [], []
    for key, by_id in runs.items():
        rows = list(by_id.values())
        for category, ref in TABLE5.items():
            part = [r for r in rows if category == "All" or r["category"] == category]
            records.append(
                dict(
                    run=key, **summarize(part, category, ref if key in ANSWER else None)
                )
            )
    cases = [
        ("hierarchy", "cue", "hit"),
        ("hierarchy", "mix", "hit"),
        ("flat", "mix", "hit"),
    ]
    if not args.search_only:
        distances = []
        for method, prior in [
            ("mix_deepseek", "prior_deepseek"),
            ("agent_qwen", "prior_qwen"),
        ]:
            edges = [-1, 0, 30, 60, 300, 3600, 86400, 7 * 86400]
            for lo, hi in itertools.pairwise(edges):
                ids = [
                    i
                    for i, r in runs[method].items()
                    if r["distance"] is not None and lo < r["distance"] <= hi
                ]
                distances.append(
                    {
                        "run": method,
                        "min_s": lo + 1,
                        "max_s": hi,
                        "n": len(ids),
                        "correct": sum(runs[method][i]["correct"] for i in ids),
                        "prior_correct": sum(runs[prior][i]["correct"] for i in ids),
                    }
                )
        save(out / "distance.csv", distances)
        cases += [
            ("prior_qwen", "agent_qwen", "correct"),
            ("prior_deepseek", "mix_deepseek", "correct"),
            ("mix_deepseek", "rotate_deepseek", "correct"),
        ]

        def predictions(name):
            lines = (
                (base / name / "predictions.jsonl")
                .read_text(encoding="utf8")
                .splitlines()
            )
            return {r["id"]: r["predicted"] for r in map(json.loads, lines)}

        original = predictions("mix_deepseek")
        rotated = predictions("rotate_deepseek")
        stable = sum(
            original[k] == rotated[k] and original[k] in tuple("ABCD") for k in original
        )
        both = sum(
            runs["mix_deepseek"][k]["correct"] and runs["rotate_deepseek"][k]["correct"]
            for k in original
        )
        save(
            out / "rotation.csv",
            [
                {
                    "n": len(original),
                    "same_semantic_answer": stable,
                    "correct_both": both,
                }
            ],
        )
    for left, right, field in cases:
        tests.append(
            dict(
                before=left,
                after=right,
                field=field,
                **paired(runs[left], runs[right], field),
            )
        )
    save(out / "summary.csv", records)
    save(out / "paired.csv", tests)
    retrieval_plot(out, runs)
    if not args.search_only:
        answers_plot(out, runs)
        query_costs(out, base)
    print("Compared", len(runs), "complete runs")


if __name__ == "__main__":
    main()
