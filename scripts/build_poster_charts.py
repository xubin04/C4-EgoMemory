"""Build poster-native exact-aspect-ratio vector charts from frozen results."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "deliverables/poster/figures"

PLUM = "#5B2D82"
INDIGO = "#3B3F8C"
TEAL = "#0F766E"
BRICK = "#B85A52"
SLATE = "#4B5563"
GRID = "#E6E2EE"
CARD_BG = "#FAF9FC"
CARD_BORDER = "#E1DCEB"


def read_all_row(path: Path, key: str, value: str) -> dict[str, str]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return next(
            row for row in csv.DictReader(f)
            if row[key] == value and row.get("group") == "All"
        )


def build_pareto(models: dict) -> None:
    """Build exact 228x58 mm two-panel Pareto frontier chart for Card 03."""
    fig, axes = plt.subplots(1, 2, figsize=(8.98, 2.28), sharey=True)
    fig.subplots_adjust(left=0.055, right=0.99, top=0.80, bottom=0.19, wspace=0.07)

    model_specs = [
        ("4B", "4B", BRICK, "s"),
        ("8B", "8B", INDIGO, "o"),
        ("30B-A3B", "30B-A3B", TEAL, "^"),
        ("Gemma-3-12B", "Gemma-12B", PLUM, "D"),
    ]

    panel_specs = [
        (axes[0], "avg_query_tokens", "A   Fewer query tokens", "Mean tokens per question (thousands)", False),
        (axes[1], "median_latency_ms", "B   Faster answers", "Median latency (seconds, log scale)", True),
    ]

    for ax, field, title, xlabel, is_lat in panel_specs:
        ax.set_facecolor("#FAF9FC")
        ax.set_title(title, loc="left", color=PLUM, fontsize=10.2, fontweight="bold", pad=5)
        ax.set_xlabel(xlabel, color=SLATE, fontsize=8.8, labelpad=3)
        ax.axvspan(0.45, 6.6 if not is_lat else 5.2, ymin=0.48, ymax=1.0, color="#E7F4F0", zorder=0)
        ax.grid(axis="y", color=GRID, linewidth=0.65, linestyle="--", zorder=0)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#CFC9DC")
        ax.tick_params(axis="both", length=0, labelsize=8.4, pad=3)

        points: list[tuple[float, float]] = []
        for key, short, color, marker in model_specs:
            rows = {r["method"]: r for r in models[key]["metrics"]}
            base = rows["M1"]
            best = max(
                (r for m, r in rows.items() if m.startswith(("M2", "M3"))),
                key=lambda r: r["accuracy"],
            )
            start = (base[field] / 1000.0, 100.0 * base["accuracy"])
            end = (best[field] / 1000.0, 100.0 * best["accuracy"])
            points.extend([start, end])

            ax.annotate(
                "", xy=end, xytext=start,
                arrowprops=dict(arrowstyle="-|>", lw=1.7, color=color, mutation_scale=12, shrinkA=4, shrinkB=4),
                zorder=3,
            )
            ax.plot(*start, marker=marker, ms=6.2, color=color, mfc="white", mew=1.5, zorder=4)
            ax.plot(*end, marker=marker, ms=6.8, color=color, mec="white", mew=0.6, zorder=5)

            factor = base[field] / best[field]
            if is_lat:
                if key == "30B-A3B":
                    lbl = f"30B-A3B (3B act.)\n{factor:.1f}× faster"
                    xy, ha = (0.62, 62.3), "left"
                elif key == "8B":
                    lbl = f"8B  {factor:.1f}× faster"
                    xy, ha = (11.5, 62.7), "left"
                elif key == "Gemma-3-12B":
                    lbl = f"Gemma-12B  {factor:.1f}× faster"
                    xy, ha = (16.5, 55.6), "left"
                else:
                    lbl = f"4B  {factor:.1f}× faster"
                    xy, ha = (0.62, 45.4), "left"
            else:
                gain = end[1] - start[1]
                if key == "30B-A3B":
                    lbl = f"30B-A3B (3B act.) +{gain:.1f} pts\n{end[1]:.1f}% · {factor:.1f}× fewer"
                    xy, ha = (0.75, 62.4), "left"
                elif key == "8B":
                    lbl = f"8B  +{gain:.1f} pts\n{end[1]:.1f}% · {factor:.1f}× fewer"
                    xy, ha = (10.3, 62.4), "left"
                elif key == "4B":
                    lbl = f"4B  +{gain:.1f} pts"
                    xy, ha = (1.1, 53.6), "left"
                else:
                    lbl = f"Gemma-12B  +{gain:.1f} pts"
                    xy, ha = (1.1, 46.8), "left"
            ax.text(*xy, lbl, color=color, fontsize=8.0, fontweight="bold", va="center", ha=ha, zorder=6)

        front: list[tuple[float, float]] = []
        for xv, yv in sorted(points, key=lambda pt: (pt[0], -pt[1])):
            if not front or yv > front[-1][1]:
                front.append((xv, yv))
        ax.plot(*zip(*front), color=SLATE, lw=1.2, ls="--", zorder=2)
        ax.set_ylim(42.5, 65.5)
        ax.set_yticks([44, 48, 52, 56, 60, 64])

    axes[0].set_xlim(0.45, 19.0)
    axes[0].set_xticks([3, 6, 9, 12, 15, 18])
    axes[0].set_ylabel("QA accuracy (%)", color=SLATE, fontsize=8.8, labelpad=3)

    axes[1].set_xscale("log")
    axes[1].set_xlim(0.52, 260)
    axes[1].set_xticks([1, 3, 10, 30, 100, 200], ["1", "3", "10", "30", "100", "200"])
    axes[1].minorticks_off()

    fig.text(
        0.52, 0.935,
        "Open: uniform M1   →   Filled: best memory readout   ·   Dashed: Pareto frontier",
        ha="center", va="center", fontsize=8.9, fontweight="bold", color=SLATE,
    )
    fig.savefig(FIG / "poster_pareto.pdf", pad_inches=0.01)
    plt.close(fig)


def build_ablation(models: dict) -> None:
    """Build exact 228x31 mm 8B ablation chart in a matching framed card for Card 03."""
    r = {x["method"]: x for x in models["8B"]["metrics"]}
    methods = ["M0", "M2-text", "M1", "M2", "M2-causal", "M3-Focus-no-rerank", "M3-Focus"]
    labels = ["M0", "Text", "M1", "M2", "Active", "No-RR", "Focus"]
    vals = [100.0 * r[m]["accuracy"] for m in methods]

    fig = plt.figure(figsize=(8.98, 1.22))
    overlay = fig.add_axes([0, 0, 1, 1], zorder=0)
    overlay.set_axis_off()
    overlay.set_xlim(0, 1)
    overlay.set_ylim(0, 1)
    overlay.add_artist(
        FancyBboxPatch(
            (0.004, 0.015), 0.992, 0.965,
            boxstyle="round,pad=0.002,rounding_size=0.04",
            facecolor=CARD_BG, edgecolor=CARD_BORDER, linewidth=0.75,
        )
    )

    ax = fig.add_axes([0.055, 0.34, 0.925, 0.56], facecolor=CARD_BG, zorder=2)
    x = np.arange(len(methods))
    colors = [PLUM, "#694087", "#765397", "#8467A6", "#638F9A", "#3B998D", TEAL]
    bars = ax.bar(x, np.array(vals) - 35.0, bottom=35.0, width=0.56, color=colors, zorder=3)

    ax.set_ylim(35, 81)
    ax.set_yticks([40, 50, 60], ["40%", "50%", "60%"])
    ax.set_xticks(x, labels)
    ax.grid(axis="y", color=GRID, linewidth=0.65, zorder=0)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="both", length=0, pad=2.5, labelsize=9.2)

    for b, v in zip(bars, vals):
        ax.text(
            b.get_x() + b.get_width() / 2.0, v + 0.7, f"{v:.1f}%",
            ha="center", va="bottom",
            color=TEAL if v == vals[-1] else PLUM,
            fontsize=9.4, fontweight="bold",
        )

    ax.plot([2, 2, 6, 6], [69.2, 72.2, 72.2, 69.2], color=TEAL, lw=1.05, clip_on=False)
    ax.text(4, 73.2, "+6.7 pts vs. M1", ha="center", va="bottom", color=TEAL, fontsize=9.4, fontweight="bold")
    fig.text(
        0.515, 0.055,
        "8B progression (Test-150): Focus vs. Text p=0.0013 (33 fixed, 11 regressed)  ·  Index break-even: 66.4 / 99.7 q/h",
        ha="center", va="bottom", fontsize=8.8, color=SLATE,
    )
    fig.savefig(FIG / "poster_ablation.pdf", pad_inches=0.01)
    plt.close(fig)


def build_clarification(models: dict) -> None:
    """Build exact 148x47 mm unified-palette clarification chart for Card 04."""
    fig, (ax, misses) = plt.subplots(
        1, 2, figsize=(5.83, 1.85),
        gridspec_kw={"width_ratios": [2.12, 1.0], "wspace": 0.36},
    )
    fig.subplots_adjust(left=0.095, right=0.975, top=0.83, bottom=0.22)

    model_specs = [
        ("4B", "4B", BRICK, "s"),
        ("8B", "8B", INDIGO, "o"),
        ("30B-A3B", "30B", TEAL, "^"),
        ("Gemma-3-12B", "Gemma", PLUM, "D"),
    ]
    policies = {k: {r["method"]: r for r in models[k]["rq2_summary"]} for k, *_ in model_specs}
    guarded = [policies[k]["guarded_rewrite"] for k, *_ in model_specs]
    extra = [100.0 * r["unnecessary_followup_rate"] for r in guarded]
    acc = [100.0 * r["accuracy"] for r in guarded]

    ax.set_facecolor(CARD_BG)
    ax.axvspan(96.5, 104.0, color="#F8E8E6", zorder=0)
    ax.fill_between([min(extra) - 3.5, max(extra) + 3.5], min(acc) - 1.5, max(acc) + 1.5,
                    color="#DDF2EC", zorder=0)
    for i, (key, short, color, marker) in enumerate(model_specs):
        always = policies[key]["always_append"]
        start = (100.0 * always["unnecessary_followup_rate"], 100.0 * always["accuracy"])
        end = (extra[i], acc[i])
        ax.annotate(
            "", xy=end, xytext=start,
            arrowprops=dict(arrowstyle="-|>", color=color, lw=1.45, alpha=0.9, mutation_scale=10.5,
                            shrinkA=3.5, shrinkB=3.5),
            zorder=3,
        )
        ax.plot(*start, marker, color=color, ms=5.8, mfc="white", mew=1.4, zorder=4)
        ax.plot(*end, marker, color=color, ms=8.0 if key == "8B" else 5.8, mec="white", mew=0.6, zorder=5)
        ax.text(103.5, start[1], short, color=color, va="center", ha="left", fontsize=8.0, fontweight="bold")

    ax.text(1.5, 70.6, "Guarded C2 sweet spot", color=TEAL, fontsize=8.5, fontweight="bold")
    ax.text(1.5, 67.7, f"{min(acc):.1f}–{max(acc):.1f}% accuracy", color=TEAL, fontsize=7.9)
    ax.text(1.5, 64.9, f"{min(extra):.1f}–{max(extra):.1f}% extra asks", color=TEAL, fontsize=7.9)
    ax.text(100.0, 71.2, "Always ask", ha="center", color=BRICK, fontsize=8.0, fontweight="bold")
    ax.annotate(
        "8B + Gemma", xy=(extra[1], acc[1]), xytext=(17, 51.8), ha="center",
        fontsize=7.8, color=SLATE, fontweight="bold",
        arrowprops=dict(arrowstyle="-", color=SLATE, lw=0.8, shrinkB=5),
    )
    ax.text(94.5, 47.7, f"8B: {100.0 * policies['8B']['always_append']['accuracy']:.1f}% accuracy",
            ha="right", color=BRICK, fontsize=7.9, fontweight="bold")

    ax.set(xlim=(-3, 121), ylim=(46, 74.0), xticks=[0, 25, 50, 75, 100], yticks=[50, 55, 60, 65, 70])
    ax.set_xlabel("Extra asks on clear queries (%)", color=SLATE, fontsize=8.2, labelpad=2.5)
    ax.set_ylabel("Test-28 accuracy (%)", color=SLATE, fontsize=8.2, labelpad=2.5)
    ax.set_title(f"A  C2 cuts extra asks {100 - max(extra):.0f}–{100 - min(extra):.0f}%",
                 loc="left", color=PLUM, fontsize=8.9, fontweight="bold", pad=4)
    ax.grid(axis="y", color=GRID, linewidth=0.6, linestyle="--", zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#CFC9DC")
    ax.tick_params(axis="both", length=0, labelsize=7.8, pad=2.5)

    misses.set_facecolor(CARD_BG)
    miss_vals = [100.0 * r["missed_ambiguity_rate"] for r in guarded]
    miss_colors = [c for _, _, c, _ in model_specs]
    y_pos = np.arange(4)
    bars = misses.barh(y_pos, miss_vals, color=miss_colors, height=0.52, zorder=3)
    for bar, v, c in zip(bars, miss_vals, miss_colors):
        misses.text(v + 3.0, bar.get_y() + bar.get_height() / 2.0, f"{v:.1f}%",
                    va="center", ha="left", fontsize=8.0, fontweight="bold", color=c)
    misses.set_yticks(y_pos, ["4B", "8B", "30B-A3B", "Gemma"])
    misses.invert_yaxis()
    misses.set(xlim=(0, 124), xticks=[0, 50, 100])
    misses.set_xlabel("Ambiguous missed (%)", color=SLATE, fontsize=8.2, labelpad=2.5)
    misses.set_title("B  4B misses most", loc="left", color=PLUM, fontsize=8.9, fontweight="bold", pad=4)
    misses.grid(axis="x", color=GRID, linewidth=0.6, linestyle="--", zorder=0)
    misses.spines[["top", "right", "left"]].set_visible(False)
    misses.spines["bottom"].set_color("#CFC9DC")
    misses.tick_params(axis="both", length=0, labelsize=7.8, pad=2.5)

    fig.savefig(FIG / "poster_clarification.pdf", pad_inches=0.01)
    plt.close(fig)


def build_diagnostics(models: dict, prior: dict[str, str], event: dict[str, str]) -> None:
    """Build exact 170x70 mm 2x2 boxed mini-panel diagnostics chart for Card 06."""
    err = models["8B"]["error_summary"]
    counts = {m: err[m]["counts"] for m in ("M1", "M2", "M3-Focus")}
    look = {
        m: next(x for x in models["8B"]["lookback"][m] if x["bucket"] == ">120s")
        for m in ("M2-causal", "M3-Focus")
    }
    qtype = {
        n: {x["category"]: x for x in models[n]["qtype"]["M3-Focus"]}
        for n in ("4B", "8B", "30B-A3B", "Gemma-3-12B")
    }

    fig = plt.figure(figsize=(6.69, 2.76))

    # Background rounded mini-cards eliminating internal white gaps.
    overlay = fig.add_axes([0, 0, 1, 1], zorder=0)
    overlay.set_axis_off()
    overlay.set_xlim(0, 1)
    overlay.set_ylim(0, 1)
    for x0, y0, w, h in [
        (0.010, 0.495, 0.478, 0.490),
        (0.512, 0.495, 0.478, 0.490),
        (0.010, 0.012, 0.478, 0.455),
        (0.512, 0.012, 0.478, 0.455),
    ]:
        overlay.add_artist(
            FancyBboxPatch(
                (x0, y0), w, h,
                boxstyle="round,pad=0.004,rounding_size=0.022",
                facecolor=CARD_BG, edgecolor=CARD_BORDER, linewidth=0.75,
            )
        )

    # Panel 1 (Top-left): 8B retrieval outcomes (n=150).
    left = fig.add_axes([0.135, 0.555, 0.335, 0.265], facecolor=CARD_BG, zorder=2)
    fig.text(0.030, 0.935, "8B retrieval outcomes (n=150)", color=PLUM, fontsize=9.0, fontweight="bold")
    y = np.arange(3)
    wrong = [counts[m]["retrieved_but_wrong"] for m in ("M1", "M2", "M3-Focus")]
    correct = [counts[m]["retrieved_and_correct"] for m in ("M1", "M2", "M3-Focus")]
    left.barh(y + 0.17, wrong, 0.30, color=[PLUM, "#9A79B4", TEAL], label="Hit-but-wrong")
    left.barh(y - 0.17, correct, 0.30, color=["#B8ADC2", "#D3C8DB", "#82BFB5"], label="Hit-and-correct")
    left.set_yticks(y, ["M1", "M2", "M3-Focus"])
    left.invert_yaxis()
    left.set_xlim(0, 94)
    left.set_xticks([0, 25, 50, 75])
    left.grid(axis="x", color=GRID, linewidth=0.6)
    left.spines[["top", "right", "left"]].set_visible(False)
    left.tick_params(axis="both", length=0, labelsize=7.4)
    for yy, wv, cv in zip(y, wrong, correct):
        left.text(wv + 1.8, yy + 0.17, str(wv), va="center", fontsize=7.1,
                  color=TEAL if yy == 2 else PLUM, fontweight="bold")
        left.text(cv + 1.8, yy - 0.17, str(cv), va="center", fontsize=7.1, color=SLATE)
    left.legend(
        frameon=False, fontsize=6.6, ncols=2, loc="upper center",
        bbox_to_anchor=(0.48, 1.24), handlelength=0.9, columnspacing=0.6, borderaxespad=0,
    )

    # Panel 2 (Top-right): Counting vs. other questions.
    names = ("4B", "8B", "30B-A3B", "Gemma-3-12B")
    cnt = np.array([100.0 * qtype[n]["Counting"]["accuracy"] for n in names])
    oth = np.array([100.0 * qtype[n]["Non-Counting"]["accuracy"] for n in names])
    gap = oth - cnt
    xx = np.arange(4)
    w = 0.33

    counting = fig.add_axes([0.590, 0.555, 0.382, 0.240], facecolor=CARD_BG, zorder=2)
    fig.text(0.532, 0.935, "Counting vs. other questions", color=PLUM, fontsize=9.0, fontweight="bold")
    fig.text(0.532, 0.870, f"100% evidence; counting gap: {gap.min():.1f}–{gap.max():.1f} pts",
             color=SLATE, fontsize=7.1)
    counting.bar(xx - w / 2 - 0.02, cnt, w, color=BRICK, label="Counting (n=15)")
    counting.bar(xx + w / 2 + 0.02, oth, w, color=TEAL, label="Non-counting (n=135)")
    counting.set_xticks(xx, ["4B", "8B", "30B-A3B", "Gemma"])
    counting.set_ylim(0, 80)
    counting.set_yticks([0, 25, 50, 75], ["0", "25", "50", "75%"])
    counting.grid(axis="y", color=GRID, linewidth=0.6)
    counting.spines[["top", "right", "left"]].set_visible(False)
    counting.tick_params(axis="both", length=0, labelsize=7.4)
    counting.legend(
        frameon=False, fontsize=6.5, ncols=2, loc="upper center",
        bbox_to_anchor=(0.49, 1.22), handlelength=0.9, columnspacing=0.5, borderaxespad=0,
    )
    for x0, v1, v2 in zip(xx, cnt, oth):
        counting.text(x0 - w / 2 - 0.02, v1 + 1.5, f"{v1:.1f}", ha="center", va="bottom", fontsize=6.5, color=BRICK)
        counting.text(x0 + w / 2 + 0.02, v2 + 1.5, f"{v2:.1f}", ha="center", va="bottom", fontsize=6.5, color=TEAL)

    # Panel 3 (Bottom-left): >120s coverage (n=8).
    coverage = fig.add_axes([0.145, 0.095, 0.320, 0.255], facecolor=CARD_BG, zorder=2)
    fig.text(0.030, 0.410, ">120s evidence coverage (n=8)", color=PLUM, fontsize=9.0, fontweight="bold")
    cov = [100.0 * look[m]["evidence_hit_rate"] for m in ("M2-causal", "M3-Focus")]
    coverage.barh([1, 0], cov, height=0.50, color=[SLATE, TEAL])
    coverage.set_yticks([1, 0], ["M2-causal", "M3-Focus"])
    coverage.set_xlim(0, 114)
    coverage.set_xticks([0, 50, 100], ["0%", "50%", "100%"])
    coverage.grid(axis="x", color=GRID, linewidth=0.6)
    coverage.spines[["top", "right", "left"]].set_visible(False)
    coverage.tick_params(axis="both", length=0, labelsize=7.5)
    for yy, v in zip([1, 0], cov):
        coverage.text(v + 2.0, yy, f"{v:.1f}%", va="center", fontsize=7.8,
                      color=TEAL if yy == 0 else SLATE, fontweight="bold")

    # Panel 4 (Bottom-right): Jake-500 DeepSeek-V3.2.
    scaling = fig.add_axes([0.655, 0.095, 0.315, 0.255], facecolor=CARD_BG, zorder=2)
    score = [float(prior["accuracy_pct"]), float(event["accuracy_pct"])]
    fig.text(0.532, 0.410, f"Jake-500 DeepSeek-V3.2: +{score[1] - score[0]:.1f} pts",
             color=PLUM, fontsize=9.0, fontweight="bold")
    scaling.barh([1, 0], score, color=[SLATE, TEAL], height=0.52)
    scaling.set_yticks([1, 0], ["No evidence", "Captions"])
    scaling.set_xlim(0, 72)
    scaling.set_xticks([0, 25, 50], ["0%", "25%", "50%"])
    scaling.grid(axis="x", color=GRID, linewidth=0.6)
    scaling.spines[["top", "right", "left"]].set_visible(False)
    scaling.tick_params(axis="both", length=0, labelsize=7.5)
    for yy, v in zip([1, 0], score):
        scaling.text(v + 1.5, yy, f"{v:.1f}%", va="center", fontsize=7.8,
                     color=TEAL if yy == 0 else SLATE, fontweight="bold")

    fig.savefig(FIG / "poster_diagnostics.pdf", pad_inches=0.01)
    plt.close(fig)


def main() -> None:
    data = json.loads((ROOT / "results/groundvqa/test/analysis_summary.json").read_text(encoding="utf-8"))
    prior = read_all_row(ROOT / "results/egolifeqa/jake/comparison/summary.csv", "run", "prior_deepseek")
    event = read_all_row(ROOT / "results/egolifeqa/jake_events/event_deepseek/metrics.csv", "group", "All")
    assert float(prior["accuracy_pct"]) == 31.4 and float(event["accuracy_pct"]) == 55.2

    FIG.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10.0,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.edgecolor": "#D7D8DC",
        "xtick.color": SLATE,
        "ytick.color": SLATE,
        "text.color": SLATE,
    })

    models = data["models"]
    build_pareto(models)
    build_ablation(models)
    build_clarification(models)
    build_diagnostics(models, prior, event)


if __name__ == "__main__":
    main()
