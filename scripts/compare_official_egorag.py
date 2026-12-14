"""Rebuild the paired dev analysis from logged predictions, without network access."""
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "results/groundvqa/dev"
OLD = ROOT / "paper_method_v3"
OUT = ROOT / "official_comparison"


def read(path):
    return [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]


def save(name, rows):
    with (OUT / name).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def coverage(intervals, windows):
    # Intervals are non-overlapping native clips after de-duplication.
    return max(sum(max(0, min(d, b)-max(c, a)) for c, d in set(intervals))/(b-a)
               for a, b in windows if b > a)


def metrics(rows, base):
    def avg(key):
        return round(mean(x[key] for x in rows), 3)
    labeled = rows[0]["correct"] is not None
    before = [base[x["id"]]["correct"] for x in rows]
    return dict(method=rows[0]["method"], n=len(rows),
                correct=sum(x["correct"] for x in rows) if labeled else "",
                hits=sum(x["hit"] for x in rows),
                half=sum(x["half"] for x in rows) if rows[0]["half"] != "" else "",
                joint=sum(x["correct"] and x["hit"] for x in rows) if labeled else "",
                gained=sum(x["correct"] and not b for x, b in zip(rows, before)) if labeled else "",
                lost=sum(not x["correct"] and b for x, b in zip(rows, before)) if labeled else "",
                valid=sum(x["valid"] for x in rows),
                distinct=avg("distinct") if rows[0]["distinct"] else "",
                cards_empty=sum(x["cards"] == 0 for x in rows) if rows[0]["cards"] != "" else "",
                query_tokens=avg("tokens"), route_api_ms=avg("search_ms"),
                answer_api_ms=avg("answer_ms") if labeled else "",
                total_ms=avg("total_ms") if labeled else "",
                retrieval_wall_ms=avg("retrieval_wall_ms") if rows[0]["retrieval_wall_ms"] != "" else "")


def build():
    groups = defaultdict(list)
    spans = {c["clip_id"]: (c["start_time"], c["end_time"])
             for c in read(OLD / "memory/clip_memory.jsonl")}
    paths = [OLD / f"evaluation/{f}/predictions.jsonl" for f in ("baselines", "m2")]
    for name in ("official", "official_full", "official_question", "official_visual",
                 "official_search", "official_rerank", "official_bypass", "official_controls"):
        paths.append(ROOT / name / "predictions.jsonl")
    for path in paths:
        for r in read(path):
            if "calls" in r:
                model = "Q" if r["model"].startswith("Qwen") else "D"
                method = (r["unit"] + "/" + r["mode"] + "/" + model
                          if r["mode"] != "retrieval" else r["unit"] + "/search")
                if r["mode"] == "prior":
                    method = "no evidence/D"
                ids = [e["clip_id"] for e in r["evidence"]]
                for e in r["evidence"]:
                    assert spans[e["clip_id"]] == (e["start"], e["end"])
                    assert e["clip_id"].startswith(r["video_id"]+"_") and e["end"] <= r["query_time"]
                tokens = sum(c["tokens"] for c in r["calls"])
                search = sum(c["ms"] for c in r["calls"] if c["stage"] in ("rewrite", "route", "rerank"))
                answer = sum(c["ms"] for c in r["calls"])-search
                cards = len(r["cards"]) if r["mode"] == "cards" else ""
            else:
                method, ids = r["method"], r["evidence_ids"]
                tokens = sum(r.get(k) or 0 for k in ("input_tokens", "output_tokens",
                                                      "rewrite_input_tokens", "rewrite_output_tokens"))
                search = r["retrieval_latency_ms"] + r["rewrite_latency_ms"]
                answer, cards = r["answer_latency_ms"], ""
            intervals = [spans[key] for key in ids]
            fraction = coverage(intervals, r["target_windows"]) if ids else None
            groups[method].append(dict(method=method, id=r["question_id"], question=r["question"],
                gold=r["gold"], predicted=r["predicted"], correct=r["correct"], hit=r["target_hit"],
                valid=r["temporal_valid"], half=fraction >= .5 if ids else "",
                coverage=round(fraction, 4) if ids else "", distinct=len(set(ids)) if ids else "",
                windows=str(r["target_windows"]), selected=str(intervals), cards=cards,
                tokens=tokens, search_ms=search, answer_ms=answer, total_ms=search+answer,
                retrieval_wall_ms=r.get("retrieval_wall_ms", "")))
    base = {x["id"]: x for x in groups["M2"]}
    for rows in groups.values():
        rows.sort(key=lambda x: x["id"])
        assert len(rows) == len(base) == 20 and {r["id"] for r in rows} == set(base)
        for row in rows:
            for key in ("gold", "windows", "question"):
                assert row[key] == base[row["id"]][key]
    save("per_question.csv", [r for rows in groups.values() for r in rows])
    summary = [metrics(rows, base) for rows in groups.values()]
    save("metrics.csv", summary)
    return [s for s in summary if s["correct"] != ""], groups


def charts(summary, groups):
    methods = [s["method"] for s in summary]
    y = np.arange(len(methods))
    fig, axes = plt.subplots(1, 3, figsize=(13, 7), sharey=True, layout="constrained")
    for ax, field, title, color in zip(axes, ["correct", "hits", "joint"],
            ["Correct", "Window hit", "Correct + hit"], ["#176584", "#c77832", "#14856e"]):
        values = [s[field] for s in summary]
        ax.barh(y, values, color=color, height=.6)
        ax.set(xlim=(0, 20), xticks=[0, 5, 10, 15, 20], yticks=y, yticklabels=methods)
        ax.set_title(title, loc="left", weight="bold")
        ax.spines[:].set_visible(False)
        for i, v in enumerate(values):
            ax.text(v+.35, i, str(v), va="center")
    axes[0].invert_yaxis()
    fig.suptitle("GroundVQA dev   /   20 questions      •      Q = Qwen3-VL-8B     D = DeepSeek-V3.2",
                 weight="bold")
    fig.supxlabel("M0 and M1 use frame timestamps. Other rows use clip intervals. Tolerance ±0.5 s.", size=10)
    fig.savefig(OUT / "outcomes.png", dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11, 6), sharey=True, layout="constrained")
    for ax, field, title, scale in zip(axes, ["query_tokens", "total_ms"],
                                       ["Tokens per query", "Summed stage durations (s)"], [1, 1000]):
        values = [s[field]/scale for s in summary]
        ax.barh(y, values, height=.55, color="#455785" if scale == 1 else "#26837b")
        ax.set(yticks=y, yticklabels=methods, xlim=(0, max(values)*1.23))
        ax.set_title(title, loc="left", weight="bold")
        ax.spines[:].set_visible(False)
        for i, v in enumerate(values):
            ax.text(v+max(values)*.02, i, f"{v:,.1f}", va="center")
    axes[0].invert_yaxis()
    fig.supxlabel("Logical call totals including cached calls. Not billed usage or batch wall time.", size=10)
    fig.savefig(OUT / "cost.png", dpi=160)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(12, 6), layout="constrained")
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    colors = ["#e6e9ef", "#dd8452", "#709dce", "#12836d"]
    grid = [[2*int(x["correct"])+int(x["hit"]) for x in groups[m]] for m in methods]
    ax.imshow(grid, cmap=ListedColormap(colors), vmin=0, vmax=3, aspect="auto")
    ax.set(xticks=range(20), xticklabels=[r["id"][-6:].replace("_q0", ".") for r in groups["M2"]],
           yticks=y, yticklabels=methods)
    for x in (8.5, 16.5):
        ax.axvline(x, color="white", lw=3)
    ax.set_title("Paired outcomes by video and question", loc="left", pad=15, weight="bold")
    ax.legend(handles=[Patch(color=c, label=l) for c,l in zip(colors,
              ["Neither", "Hit only", "Correct only", "Both"])], loc="upper center",
              ncol=4, bbox_to_anchor=(.5, -.07), frameon=False)
    fig.savefig(OUT / "paired.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    charts(*build())
