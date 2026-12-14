"""Unified plotting CLI for data audit, AC focus, GroundVQA, and EgoLife benchmarks."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]


def cmd_audit(args: argparse.Namespace) -> None:
    labels = [
        "30 s clip captions",
        "Clips with structured memory",
        "Clips with state changes",
        "Six-second windows processed",
    ]
    values = [100.0, 33 / 137 * 100, 9 / 137 * 100, 46 / 683 * 100]
    details = ["137/137", "33/137", "9/137", "46/683"]
    colors = ["#2E8B57", "#E0A12B", "#D76745", "#B34747"]

    fig, ax = plt.subplots(figsize=(10, 4.8))
    bars = ax.barh(labels, values, color=colors, height=0.58)
    ax.invert_yaxis()
    ax.set_xlim(0, 108)
    ax.set_xlabel("Coverage (%)")
    ax.set_title("EgoMemory data readiness")
    ax.grid(axis="x", alpha=0.2)
    for bar, val, detail in zip(bars, values, details):
        ax.text(val + 1.2, bar.get_y() + bar.get_height() / 2, f"{val:.1f}%  ({detail})", va="center", fontsize=10)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(args.output, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(args.output)


def cmd_focus(args: argparse.Namespace) -> None:
    with (args.directory / "coverage.csv").open(encoding="utf-8") as f:
        data = list(csv.DictReader(f))
    with (args.directory / "cached_scores.csv").open(encoding="utf-8") as f:
        cache = list(csv.DictReader(f))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    fig.subplots_adjust(left=0.113, right=0.96, top=0.74, bottom=0.20, wspace=0.57)
    fig.text(0.03, 0.90, "C4   /   Evidence coverage and query cost", fontsize=18, weight="bold", color="#14364b")
    for ax, rows, title in zip(axes, [data, cache[:4]], ["Decoded frames in target interval", "Cached answers & tokens/query"]):
        ax.set_title(title, loc="left", color="#14364b", fontsize=12, pad=13)
        ax.set_yticks(range(len(rows)), [x["method"] for x in rows])
        ax.set_xlim(0, 23)
        ax.grid(axis="x", color="#e6eeef")
        ax.invert_yaxis()
        ax.spines[:].set_visible(False)
    for i, x in enumerate(data):
        a, b = int(x["hit"]), int(x["at_least_two"])
        axes[0].barh(i, a, color="#93d2d0", height=0.54)
        axes[0].barh(i, b, color="#08776f", height=0.54)
        axes[0].text(a + 0.32, i, f"{b}/{a}", va="center", fontsize=9)
    for i, x in enumerate(cache[:4]):
        a = int(x["correct"])
        axes[1].barh(i, a, color="#315b87", height=0.52)
        axes[1].text(a + 0.32, i, f"{a}   ({float(x['avg_query_tokens']):,.0f})", va="center", fontsize=9)
    out = args.directory / "comparison.png"
    fig.savefig(out, dpi=145, facecolor="white")
    plt.close(fig)
    print(out)


def cmd_groundvqa(args: argparse.Namespace) -> None:
    with args.summary_csv.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    labels = [f"{r['experiment']}\n{r['method']}" for r in rows]
    recall = [float(r["evidence_recall_at_3"]) for r in rows]
    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(labels, recall, color="#4C78A8")
    ax.bar_label(bars, labels=[f"{v:.0%}" for v in recall], padding=3)
    ax.set_ylim(0, 0.8)
    ax.set_ylabel("Evidence hit / Recall@3")
    ax.set_title("GroundVQA development retrieval ablation")
    ax.tick_params(axis="x", rotation=15)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(args.output, dpi=180)
    plt.close(fig)
    print(args.output)


def cmd_egolife(args: argparse.Namespace) -> None:
    with args.summary_csv.open(encoding="utf-8-sig", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r.get("group") == "All" and r.get("accuracy_pct")]
    labels = [r["run"] for r in rows]
    acc = [float(r["accuracy_pct"]) for r in rows]
    fig, ax = plt.subplots(figsize=(9, 4.8))
    bars = ax.barh(labels, acc, color="#285f88")
    ax.bar_label(bars, labels=[f"{v:.1f}%" for v in acc], padding=4)
    ax.set_xlim(0, max(acc or [60]) + 10)
    ax.set_xlabel("Accuracy (%)")
    ax.set_title("EgoLifeQA (A1_JAKE, n=500) accuracy comparison")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(args.output, dpi=160)
    plt.close(fig)
    print(args.output)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_audit = sub.add_parser("audit", help="Plot data audit coverage chart")
    p_audit.add_argument("--output", type=Path, default=ROOT / "results/data_audit/data_readiness_overview.png")
    p_audit.set_defaults(func=cmd_audit)

    p_focus = sub.add_parser("focus", help="Plot AC Focus comparison figure")
    p_focus.add_argument("--directory", type=Path, default=ROOT / "results/ac_focus")
    p_focus.set_defaults(func=cmd_focus)

    p_gvqa = sub.add_parser("groundvqa", help="Plot GroundVQA experiment summary figure")
    p_gvqa.add_argument("--summary-csv", type=Path, default=ROOT / "results/groundvqa/dev/paper_method_v3/evaluation/summary/experiment_summary.csv")
    p_gvqa.add_argument("--output", type=Path, default=ROOT / "results/groundvqa/dev/paper_method_v3/evaluation/summary/retrieval_ablation.png")
    p_gvqa.set_defaults(func=cmd_groundvqa)

    p_ego = sub.add_parser("egolife", help="Plot EgoLifeQA comparison figure")
    p_ego.add_argument("--summary-csv", type=Path, default=ROOT / "results/egolifeqa/jake/comparison/summary.csv")
    p_ego.add_argument("--output", type=Path, default=ROOT / "results/egolifeqa/jake/comparison/answers.png")
    p_ego.set_defaults(func=cmd_egolife)

    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
