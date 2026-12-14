"""Draw only aggregate dev metrics, without access to videos, prompts, keys or annotations."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    directory = Path(__file__).resolve().parents[1] / "results/ac_focus"
    with (directory / "coverage.csv").open(encoding="utf8") as f:
        data = list(csv.DictReader(f))
    with (directory / "cached_scores.csv").open(encoding="utf8") as f:
        cache = list(csv.DictReader(f))
    assert all(x["clock"] == "decoded" for x in data)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    fig.subplots_adjust(left=.113, right=.96, top=.74, bottom=.20, wspace=.57)
    fig.text(.03, .90, "C4   /   Evidence coverage and query cost", fontsize=18,
             weight="bold", color="#14364b")
    for ax, rows, title in zip(axes, [data, cache[:4]],
                               ["Decoded frames in the target interval", "Cached answers and tokens per query"]):
        ax.set_title(title, loc="left", color="#14364b", fontsize=12, pad=13)
        ax.set_yticks(range(len(rows)), [x["method"] for x in rows])
        ax.set_xlim(0, 23)
        ax.set_xticks([0, 5, 10, 15, 20])
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#e6eeef")
        ax.invert_yaxis()
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6, labelcolor="#29495c")
    for i, x in enumerate(data):
        a, b = int(x["hit"]), int(x["at_least_two"])
        axes[0].barh(i, a, color="#93d2d0", height=.54)
        axes[0].barh(i, b, color="#08776f", height=.54)
        axes[0].text(a+.32, i, f"{b}/{a}", va="center", fontsize=9)
    for i, x in enumerate(cache[:4]):
        a = int(x["correct"])
        axes[1].barh(i, a, color="#315b87", height=.52)
        axes[1].text(a+.32, i, f"{a}   ({float(x['avg_query_tokens']):,.0f})", va="center", fontsize=9)
    fig.text(.113, .07, "Questions with 2+ frames (dark) / 1+ frame (total)", fontsize=9)
    fig.text(.634, .07, "Correct out of 20   (mean tokens)", fontsize=9)
    fig.savefig(directory / "comparison.png", dpi=145, facecolor="white")


if __name__ == "__main__":
    main()
