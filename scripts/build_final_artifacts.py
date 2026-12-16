"""Generate deep offline analyses, 6 publication figures, failure cases, and web demo Test-150 export."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
import re
import shutil
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
TEST_JSON = ROOT / "data_qaEgo4D" / "test" / "groundvqa-c4-short-test-150.json"
AMB_TEST_JSON = ROOT / "data_qaEgo4D" / "test" / "ambiguity_test.json"
RES_DIR = ROOT / "results" / "groundvqa" / "test"
FIG_DIR = RES_DIR / "figures"
DOCS_OUT = ROOT / "docs" / "test_benchmark_data.js"
REPORT_FIGS = [
    "fig1_pareto_frontier.pdf",
    "fig2_method_ablation.pdf",
    "fig3_breakeven_cost.pdf",
    "fig4_quadrant_breakdown.pdf",
    "fig5_lookback_distance.pdf",
    "fig6_rq2_clarification.pdf",
    "fig_method_overview.pdf",
    "fig_qualitative_cases.pdf",
]
POSTER_FIGS = [
    "fig1_pareto_frontier.pdf",
    "fig6_rq2_clarification.pdf",
    "fig_method_overview.pdf",
    "fig_qualitative_cases.pdf",
]

COUNT_RE = re.compile(r"\b(how many|how often|number of|count)\b", re.I)

PAL = {
    "navy": "#3C5488", "navy_light": "#A6B5CF",
    "teal": "#2E8B7F", "teal_light": "#9FCBC5",
    "ochre": "#B8862D", "ochre_light": "#DFC28D",
    "plum": "#6B3FA0", "plum_light": "#B69ED4",
    "brick": "#B85A52", "ink": "#22272E", "slate": "#4B5563",
    "gray": "#8C95A3", "grid": "#E5E7EB", "white": "#FFFFFF",
}

MODELS = {
    "4B": ("Qwen3-VL-4B", PAL["ochre"], "s"),
    "8B": ("Qwen3-VL-8B", PAL["navy"], "o"),
    "30B-A3B": ("Qwen3-VL-30B-A3B", PAL["teal"], "^"),
    "Gemma-3-12B": ("Gemma-3-12B", PAL["plum"], "D"),
}


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n <= 0:
        return 0.0, 0.0
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)


def mcnemar_exact(a: list[bool], b: list[bool]) -> dict[str, Any]:
    """Exact two-sided McNemar test on paired boolean outcomes."""
    assert len(a) == len(b)
    both_ok = sum(1 for x, y in zip(a, b) if x and y)
    only_a = sum(1 for x, y in zip(a, b) if x and not y)
    only_b = sum(1 for x, y in zip(a, b) if not x and y)
    both_bad = sum(1 for x, y in zip(a, b) if not x and not y)
    n_disc = only_a + only_b
    if n_disc == 0:
        pval = 1.0
    else:
        tail = min(only_a, only_b)
        prob = sum(math.comb(n_disc, k) for k in range(tail + 1)) / (2.0 ** n_disc)
        pval = min(1.0, 2.0 * prob)
    return {
        "n": len(a),
        "only_a": only_a,
        "only_b": only_b,
        "both_correct": both_ok,
        "both_wrong": both_bad,
        "p_value": round(pval, 6),
    }


def read_csv_rows(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def load_test_questions() -> dict[str, dict[str, Any]]:
    raw = json.loads(TEST_JSON.read_text(encoding="utf-8"))
    out: dict[str, dict[str, Any]] = {}
    letters = ("A", "B", "C", "D")
    for v_idx, entry in enumerate(raw, 1):
        vid = str(entry["video_id"])
        dur = float(entry["duration"])
        vpath = str(entry["video_path"])
        label = Path(vpath).stem
        for q_idx, conv in enumerate(entry["conversations"], 1):
            qid = str(conv.get("question_id") or f"{vid}_q{q_idx:02d}")
            qtime = min(dur, float(conv.get("query_time_sec", dur)))
            wins = [[float(s), float(e)] for s, e in conv.get("temporal_windows", [])]
            ans = str(conv["answer"])
            choices = [str(c) for c in conv["choices"]]
            norm_choices = [" ".join(c.split()) for c in choices]
            gold_letter = letters[norm_choices.index(" ".join(ans.split()))]
            max_end = max((e for _, e in wins), default=qtime)
            lookback = max(0.0, qtime - max_end)
            qtext = str(conv["question"])
            qtype = "Counting" if COUNT_RE.search(qtext) else (
                "Where" if qtext.lower().startswith("where") else (
                    "What" if qtext.lower().startswith(("what", "which")) else "Other"
                )
            )
            out[qid] = {
                "question_id": qid,
                "num": len(out) + 1,
                "video_id": vid,
                "video_label": label,
                "duration": dur,
                "query_time": qtime,
                "question": qtext,
                "choices": choices,
                "answer": ans,
                "gold": gold_letter,
                "temporal_windows": wins,
                "lookback_sec": round(lookback, 2),
                "is_counting": bool(COUNT_RE.search(qtext)),
                "qtype": qtype,
            }
    return out


def load_model_bundle(model_key: str, rq1_dir: Path, rq2_dir: Path) -> dict[str, Any]:
    metrics_rows = read_csv_rows(rq1_dir / "metrics.csv")
    cost_data = json.loads((rq1_dir / "cost_metrics.json").read_text(encoding="utf-8"))
    err_data = json.loads((rq1_dir / "error_summary.json").read_text(encoding="utf-8"))
    preds = read_jsonl(rq1_dir / "predictions.jsonl")
    rq2_rows = read_csv_rows(rq2_dir / "dialog_summary.csv")
    rq2_items = read_jsonl(rq2_dir / "per_item.jsonl")

    by_method: dict[str, dict[str, dict[str, Any]]] = {}
    for p in preds:
        by_method.setdefault(p["method"], {})[p["question_id"]] = p

    enriched_metrics = []
    for r in metrics_rows:
        m = r["method"]
        n = int(float(r["questions"]))
        acc = float(r["answer_accuracy"])
        k = round(acc * n)
        ci_lo, ci_hi = wilson_ci(k, n)
        recs = by_method.get(m, {})
        enriched_metrics.append({
            "method": m,
            "questions": n,
            "correct_count": k,
            "accuracy": acc,
            "wilson_ci95": [ci_lo, ci_hi],
            "memory_recall_at_3": float(r["memory_recall_at_3"]),
            "evidence_hit_rate": float(r["evidence_hit_rate"]),
            "avg_frames": float(r["avg_frames"]),
            "temporal_validity": float(r["temporal_validity"]),
            "avg_retrieval_ms": float(r["avg_retrieval_latency_ms"]),
            "avg_answer_ms": float(r["avg_answer_latency_ms"]),
            "median_latency_ms": float(r["median_latency_ms"]),
            "p95_latency_ms": float(r["p95_latency_ms"]),
            "avg_e2e_ms": float(r["avg_end_to_end_latency_ms"]),
            "avg_query_tokens": float(r["avg_query_tokens"]),
            "total_tokens": int(float(r["total_input_tokens"])) + int(float(r["total_output_tokens"])),
            "answer_errors": int(float(r["answer_errors"])),
            "memory_storage_bytes": int(float(r["memory_storage_bytes"])),
        })

    return {
        "model": model_key,
        "metrics": enriched_metrics,
        "cost": cost_data,
        "error_summary": err_data,
        "preds_by_method": by_method,
        "rq2_summary": [
            {
                "method": r["method"],
                "n": int(r["n"]),
                "correct": int(r["correct"]),
                "accuracy": float(r["accuracy"]),
                "asked": int(r["asked"]),
                "asked_clear": int(r["asked_clear"]),
                "ambiguous_correct": int(r["ambiguous_correct"]),
                "ambiguous_total": int(r["ambiguous_total"]),
                "ambiguous_accuracy": float(r["ambiguous_accuracy"]),
                "clear_correct": int(r["clear_correct"]),
                "clear_total": int(r["clear_total"]),
                "clear_accuracy": float(r["clear_accuracy"]),
                "unnecessary_followup_rate": float(r["unnecessary_followup_rate"]),
                "missed_ambiguity_rate": float(r["missed_ambiguity_rate"]),
            }
            for r in rq2_rows
        ],
        "rq2_items": rq2_items,
    }


def compute_breakdowns(
    questions: dict[str, dict[str, Any]],
    bundles: dict[str, dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    qids = sorted(questions.keys(), key=lambda x: questions[x]["num"])
    lookback_bins = [
        ("0-10s", 0.0, 10.0),
        ("10-30s", 10.0, 30.0),
        ("30-120s", 30.0, 120.0),
        (">120s", 120.0, 1e9),
    ]

    lookback_out: dict[str, dict[str, list[dict[str, Any]]]] = {}
    qtype_out: dict[str, dict[str, list[dict[str, Any]]]] = {}

    for mkey, b in bundles.items():
        lookback_out[mkey] = {}
        qtype_out[mkey] = {}
        for row in b["metrics"]:
            meth = row["method"]
            preds = b["preds_by_method"][meth]

            # Lookback buckets
            lb_rows = []
            for label, lo, hi in lookback_bins:
                sub = [
                    qid for qid in qids
                    if (
                        (questions[qid]["lookback_sec"] <= hi if lo == 0.0 else lo < questions[qid]["lookback_sec"] <= hi)
                    )
                ]
                if not sub:
                    continue
                corr = sum(1 for qid in sub if preds[qid]["correct"])
                hit = sum(1 for qid in sub if preds[qid].get("target_hit"))
                lb_rows.append({
                    "bucket": label,
                    "n": len(sub),
                    "correct": corr,
                    "accuracy": round(corr / len(sub), 4),
                    "evidence_hit_rate": round(hit / len(sub), 4),
                })
            lookback_out[mkey][meth] = lb_rows

            # Question type & counting
            qt_rows = []
            for name, pred_fn in [
                ("Counting", lambda q: q["is_counting"]),
                ("Non-Counting", lambda q: not q["is_counting"]),
                ("Where", lambda q: q["qtype"] == "Where"),
                ("What/Which", lambda q: q["qtype"] == "What"),
            ]:
                sub = [qid for qid in qids if pred_fn(questions[qid])]
                corr = sum(1 for qid in sub if preds[qid]["correct"])
                hit = sum(1 for qid in sub if preds[qid].get("target_hit"))
                qt_rows.append({
                    "category": name,
                    "n": len(sub),
                    "correct": corr,
                    "accuracy": round(corr / len(sub), 4),
                    "evidence_hit_rate": round(hit / len(sub), 4),
                })
            qtype_out[mkey][meth] = qt_rows

    # McNemar exact tests
    def bool_vec(mkey: str, meth: str) -> list[bool]:
        return [bool(bundles[mkey]["preds_by_method"][meth][qid]["correct"]) for qid in qids]

    def rq2_vec(mkey: str, col: str) -> list[bool]:
        return [item[col] == item["gold"] for item in bundles[mkey]["rq2_items"]]

    mcnemar_out = {
        "8b_M3_Focus_vs_M1": mcnemar_exact(bool_vec("8B", "M3-Focus"), bool_vec("8B", "M1")),
        "8b_M3_Focus_vs_M0": mcnemar_exact(bool_vec("8B", "M3-Focus"), bool_vec("8B", "M0")),
        "8b_M3_Focus_vs_M2": mcnemar_exact(bool_vec("8B", "M3-Focus"), bool_vec("8B", "M2")),
        "8b_M3_Focus_vs_M2_text": mcnemar_exact(bool_vec("8B", "M3-Focus"), bool_vec("8B", "M2-text")),
        "8b_M3_Focus_nr_vs_M1": mcnemar_exact(bool_vec("8B", "M3-Focus-no-rerank"), bool_vec("8B", "M1")),
        "8b_M2_causal_vs_M1": mcnemar_exact(bool_vec("8B", "M2-causal"), bool_vec("8B", "M1")),
        "30b_M2_causal_vs_M1": mcnemar_exact(bool_vec("30B-A3B", "M2-causal"), bool_vec("30B-A3B", "M1")),
        "30b_M2_causal_vs_M0": mcnemar_exact(bool_vec("30B-A3B", "M2-causal"), bool_vec("30B-A3B", "M0")),
        "4b_M3_Focus_vs_M1": mcnemar_exact(bool_vec("4B", "M3-Focus"), bool_vec("4B", "M1")),
        "4b_M3_Focus_vs_M0": mcnemar_exact(bool_vec("4B", "M3-Focus"), bool_vec("4B", "M0")),
        "4b_M3_Focus_nr_vs_M1": mcnemar_exact(bool_vec("4B", "M3-Focus-no-rerank"), bool_vec("4B", "M1")),
        "gemma3_M3_Focus_vs_M1": mcnemar_exact(bool_vec("Gemma-3-12B", "M3-Focus"), bool_vec("Gemma-3-12B", "M1")),
        "gemma3_M3_Focus_vs_M0": mcnemar_exact(bool_vec("Gemma-3-12B", "M3-Focus"), bool_vec("Gemma-3-12B", "M0")),
        "gemma3_M2_causal_vs_M1": mcnemar_exact(bool_vec("Gemma-3-12B", "M2-causal"), bool_vec("Gemma-3-12B", "M1")),
        "rq2_8b_always_vs_guess": mcnemar_exact(rq2_vec("8B", "always_append"), rq2_vec("8B", "guess")),
        "rq2_8b_guarded_vs_always": mcnemar_exact(rq2_vec("8B", "guarded_rewrite"), rq2_vec("8B", "always_append")),
        "rq2_30b_always_vs_guess": mcnemar_exact(rq2_vec("30B-A3B", "always_append"), rq2_vec("30B-A3B", "guess")),
        "rq2_4b_always_vs_guess": mcnemar_exact(rq2_vec("4B", "always_append"), rq2_vec("4B", "guess")),
        "rq2_gemma3_guarded_vs_guess": mcnemar_exact(rq2_vec("Gemma-3-12B", "guarded_rewrite"), rq2_vec("Gemma-3-12B", "guess")),
    }
    return lookback_out, qtype_out, mcnemar_out


def extract_curated_cases(
    questions: dict[str, dict[str, Any]],
    bundles: dict[str, dict[str, Any]],
    clip_mem: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    qids = sorted(questions.keys(), key=lambda x: questions[x]["num"])
    b8 = bundles["8B"]["preds_by_method"]
    b4 = bundles["4B"]["preds_by_method"]
    b30 = bundles["30B-A3B"]["preds_by_method"]

    def pack_case(qid: str, category: str, note: str) -> dict[str, Any]:
        q = questions[qid]
        traces = {}
        for m in ("M0", "M1", "M2", "M2-text", "M2-causal", "M3-Focus-no-rerank", "M3-Focus"):
            if m in b8 and qid in b8[m]:
                r = b8[m][qid]
                ev_clips = [
                    {
                        "clip_id": cid,
                        "span": f"{clip_mem[cid]['start_time']:.0f}-{clip_mem[cid]['end_time']:.0f}s",
                        "caption": clip_mem[cid]["visual_caption"][:220],
                    }
                    for cid in r.get("evidence_ids", []) if cid in clip_mem
                ]
                traces[m] = {
                    "predicted": r["predicted"],
                    "correct": bool(r["correct"]),
                    "target_hit": bool(r.get("target_hit")),
                    "memory_clip_hit": bool(r.get("memory_clip_hit")),
                    "frames_used": int(r.get("frames_used", 0)),
                    "total_tokens": int(r.get("total_tokens", 0)),
                    "total_ms": float(r.get("total_ms", 0.0)),
                    "evidence_ids": r.get("evidence_ids", []),
                    "evidence_clips": ev_clips,
                }
        return {
            "category": category,
            "note": note,
            "question_id": qid,
            "num": q["num"],
            "video_label": q["video_label"],
            "video_id": q["video_id"],
            "query_time": q["query_time"],
            "lookback_sec": q["lookback_sec"],
            "temporal_windows": q["temporal_windows"],
            "question": q["question"],
            "choices": q["choices"],
            "gold": q["gold"],
            "answer": q["answer"],
            "is_counting": q["is_counting"],
            "traces_8b": traces,
            "pred_4b_focus": bool(b4["M3-Focus-no-rerank"][qid]["correct"]),
            "pred_30b_m2causal": bool(b30["M2-causal"][qid]["correct"]),
        }

    # 1. M3-Focus wins where M1 & M2 fail
    m3_strict_wins = [
        qid for qid in qids
        if b8["M3-Focus"][qid]["correct"] and not b8["M1"][qid]["correct"] and not b8["M2"][qid]["correct"]
    ]
    # 2. M2-causal recovers active clip missed by M2
    m2c_wins = [
        qid for qid in qids
        if b8["M2-causal"][qid]["correct"] and not b8["M2"][qid]["correct"]
        and b8["M2-causal"][qid].get("target_hit") and not b8["M2"][qid].get("target_hit")
    ]
    # 3. Rerank rescues retrieval miss & flips answer right
    rerank_wins = [
        qid for qid in qids
        if b8["M3-Focus"][qid]["correct"] and not b8["M3-Focus-no-rerank"][qid]["correct"]
        and b8["M3-Focus"][qid].get("memory_clip_hit") and not b8["M3-Focus-no-rerank"][qid].get("memory_clip_hit")
    ]
    # 4. Counting failures even on M3-Focus
    counting_fails = [
        qid for qid in qids
        if questions[qid]["is_counting"] and not b8["M3-Focus"][qid]["correct"]
    ]
    # 5. Hit & Wrong (evidence retrieved, VLM still answers wrong)
    hit_wrong = [
        qid for qid in qids
        if not questions[qid]["is_counting"] and b8["M3-Focus"][qid].get("target_hit") and not b8["M3-Focus"][qid]["correct"]
    ]
    # 6. Miss & Wrong (retrieval & tail both miss evidence)
    miss_wrong = [
        qid for qid in qids
        if not b8["M3-Focus"][qid].get("target_hit") and not b8["M3-Focus"][qid]["correct"]
    ]

    curated = []
    for qid in m3_strict_wins[:4]:
        curated.append(pack_case(qid, "M3-Focus Win (beats M1 & M2)", "Focused causal readout succeeds where 64-frame uniform M1 and legacy M2 both fail."))
    for qid in m2c_wins[:2]:
        curated.append(pack_case(qid, "Causal Active-Clip Fix (M2-causal > M2)", "Active incomplete 30s clip sampling recovers recent evidence excluded by completed-clip-only M2."))
    for qid in rerank_wins[:2]:
        curated.append(pack_case(qid, "Listwise Rerank Win (M3-Focus > no-rerank)", "Listwise LLM reranking elevates the target clip into Top-3 and flips prediction to Gold."))
    for qid in counting_fails[:3]:
        curated.append(pack_case(qid, "Failure: Counting Bottleneck", "Evidence clip or window is present, yet repeated actions/objects under- or over-count across discrete frames."))
    for qid in hit_wrong[:3]:
        curated.append(pack_case(qid, "Failure: Hit & Wrong (Visual Misread)", "Target evidence window is hit, but fine-grained state/identity attribution fails."))
    for qid in miss_wrong[:2]:
        curated.append(pack_case(qid, "Failure: Miss & Wrong (Retrieval Gap)", "Small background object outside recent 35s tail is missed by text-indexed retrieval."))

    # RQ2 showcase pairs from 8B & 30B
    amb_raw = {x["id"]: x for x in json.loads(AMB_TEST_JSON.read_text(encoding="utf-8"))}
    b8_rq2 = {x["id"]: x for x in bundles["8B"]["rq2_items"]}
    b30_rq2 = {x["id"]: x for x in bundles["30B-A3B"]["rq2_items"]}
    rq2_cases = []
    for item_id, r8 in b8_rq2.items():
        r30 = b30_rq2[item_id]
        raw_entry = amb_raw[item_id]
        rq2_cases.append({
            "id": item_id,
            "pair_id": r8["pair_id"],
            "video_id": r8["video_id"],
            "query_time": r8["query_time"],
            "is_ambiguous": r8["is_ambiguous"],
            "question": r8["question"],
            "choices": raw_entry["input"]["choices"],
            "gold": r8["gold"],
            "gold_answer": raw_entry["annotation"]["answer"],
            "clarification_reply": raw_entry["annotation"]["clarification_reply"],
            "candidates": raw_entry["annotation"]["candidates"],
            "8B": {k: r8[k] for k in ("guess", "always_append", "guarded_rewrite", "grounded_guarded", "guarded_ask", "grounded_guarded_ask", "rewritten_question", "intent_ok")},
            "30B": {k: r30[k] for k in ("guess", "always_append", "guarded_rewrite", "grounded_guarded", "guarded_ask", "grounded_guarded_ask", "rewritten_question", "intent_ok")},
        })

    return {
        "counts": {
            "m3_strict_wins": len(m3_strict_wins),
            "m2c_wins": len(m2c_wins),
            "rerank_wins": len(rerank_wins),
            "counting_fails_8b_focus": len(counting_fails),
            "hit_wrong_8b_focus": len(hit_wrong),
            "miss_wrong_8b_focus": len(miss_wrong),
        },
        "curated_cases": curated,
        "rq2_cases": rq2_cases,
    }


def configure_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 12, "pdf.fonttype": 42,
        "figure.facecolor": PAL["white"], "axes.facecolor": "#FAFBFD",
        "text.color": PAL["ink"], "axes.labelcolor": PAL["slate"],
        "axes.titlesize": 13, "axes.titleweight": "bold", "axes.titlepad": 6, "savefig.pad_inches": .045,
        "axes.edgecolor": PAL["gray"], "axes.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False,
        "xtick.color": PAL["slate"], "ytick.color": PAL["slate"],
        "xtick.major.size": 0, "ytick.major.size": 0,
        "xtick.major.pad": 4, "ytick.major.pad": 5,
        "axes.axisbelow": True, "axes.grid": True, "axes.grid.axis": "y",
        "grid.color": PAL["grid"], "grid.linestyle": "--", "grid.linewidth": 0.85,
        "legend.frameon": False, "legend.fontsize": 11.5, "legend.columnspacing": 1.5,
        "legend.handletextpad": 0.5,
    })


def save_fig(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight", metadata={"CreationDate": None})
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig1_pareto(models):
    """Compare M1 with the highest observed memory accuracy per backbone."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.04), sharey=True, gridspec_kw={"wspace": .09})
    for ax, field, title, unit in [
        (axes[0], "avg_query_tokens", "A   Fewer query tokens", "Mean tokens per question (thousands)"),
        (axes[1], "median_latency_ms", "B   Faster answers", "Median latency (seconds, log scale)"),
    ]:
        latency = ax is axes[1]
        ax.set_title(title, loc="left")
        ax.set_xlabel(unit)
        ax.fill_between([.5, 8 if not latency else 6], 54, 65, color="#E1F4EF", zorder=0)
        points = []
        for key, (_, color, marker) in MODELS.items():
            rows = {r["method"]: r for r in models[key]["metrics"]}
            best = max((r for m, r in rows.items() if m.startswith(("M2", "M3"))),
                       key=lambda r: r["accuracy"])
            base = rows["M1"]
            start, end = [(r[field]/1000, 100*r["accuracy"]) for r in (base, best)]
            points.extend([start, end])
            ax.annotate("", end, start, arrowprops=dict(arrowstyle="-|>", lw=2, color=color,
                                                        mutation_scale=15, shrinkA=4, shrinkB=4))
            ax.plot(*start, marker, ms=8, color=color, mfc="white", mew=1.8)
            ax.plot(*end, marker, ms=9, color=color, mec="white", zorder=4)
            name = "Gemma-12B" if key.startswith("Gemma") else key
            factor = base[field] / best[field]
            if latency:
                label = f"{name}  {factor:.1f}× faster"
                xy = {"4B": (.68, 45.5), "8B": (11, 62.5), "30B-A3B": (.68, 62.5),
                      "Gemma-3-12B": (12.2, 56.8)}[key]
            else:
                label = f"{name}  +{end[1]-start[1]:.1f} pts"
                if key in ("8B", "30B-A3B"):
                    label += f"\n{end[1]:.1f}% · {factor:.1f}× fewer"
                xy = {"4B": (1.1, 53.5), "8B": (9, 62), "30B-A3B": (1.1, 62.5),
                      "Gemma-3-12B": (1.1, 46.7)}[key]
            ax.text(*xy, label, color=color, weight="bold", va="center", fontsize=10.8)
        front = []
        for x, y in sorted(points, key=lambda xy: (xy[0], -xy[1])):
            if not front or y > front[-1][1]:
                front.append((x, y))
        ax.plot(*zip(*front), color=PAL["slate"], lw=1.35, ls="--", zorder=1)
        ax.set(ylim=(42, 65), yticks=[44, 48, 52, 56, 60, 64])
    axes[0].set(xlim=(.65, 19), xticks=[3, 6, 9, 12, 15, 18], ylabel="QA accuracy (%)")
    axes[1].set(xscale="log", xlim=(.55, 260))
    axes[1].set_xticks([1, 3, 10, 30, 100, 200], ["1", "3", "10", "30", "100", "200"])
    axes[1].minorticks_off()
    fig.text(.51, 1.045, "Open: uniform M1    →    Filled: best memory readout      ·      Dashed: Pareto frontier",
             ha="center", weight="bold", fontsize=12, color=PAL["slate"])
    save_fig(fig, "fig1_pareto_frontier")


def plot_fig2_ablation(b8):
    methods = ["M0", "M2-text", "M1", "M2", "M2-causal", "M3-Focus-no-rerank", "M3-Focus"]
    labels = ["M0\nCurrent", "M2-text\nCaptions", "M1\n64 frames", "M2\nClips",
              "M2-causal\nActive", "No-RR\nNo rerank", "M3-Focus\nReranked"]
    dev = {m: [] for m in methods}
    for split in ("rq1", "rq1_ablations"):
        for row in read_jsonl(RES_DIR / "dev_ablations" / split / "predictions.jsonl"):
            if row["method"] in dev:
                dev[row["method"]].append(row["correct"])
    test = {r["method"]: r["accuracy"] * 100 for r in b8["metrics"]}
    n, = {len(v) for v in dev.values()}
    fig, ax = plt.subplots(figsize=(11.5, 2.9))
    x = np.arange(len(methods))
    bars = ax.bar(x-.22, [100*np.mean(dev[m]) for m in methods], .27, color="#D8DFE9")
    ax.bar_label(bars, fmt="%.0f", padding=2, fontsize=10, color=PAL["slate"])
    bars = ax.bar(x+.105, [test[m] for m in methods], .37,
                  color=[PAL["navy"]]*6+["#087562"])
    ax.bar_label(bars, fmt="%.1f", padding=2, fontsize=12, weight="bold")
    ax.set_xticks(x, labels, fontsize=11)
    ax.set(ylabel="QA accuracy (%)", ylim=(0, 86), yticks=[0, 20, 40, 60, 80])
    ax.set_title("8B · Frozen Test-150", loc="left", color=PAL["navy"])
    ax.set_title(f"Gray: Dev (n = {n}) · small sample, different ranking", loc="right",
                 color=PAL["slate"], fontsize=11)
    ax.text(.45, 69, "Captions can miss\nfine visual detail", ha="center", va="center",
            color=PAL["navy"], weight="bold", fontsize=11.5)
    ax.annotate(f"+{test['M3-Focus']-test['M1']:.1f} pts over M1", (6.105, 68), (2.3, 79),
                weight="bold", color="#087562", va="center",
                arrowprops=dict(arrowstyle="-|>", connectionstyle="angle,angleA=0,angleB=90", color="#087562", lw=1.7))
    save_fig(fig, "fig2_method_ablation")


def compute_breakeven(b8):
    construction = b8["cost"]["memory_construction"]
    hour = float(construction["tokens_per_video_hour"])
    video = (construction["input_tokens"] + construction["output_tokens"]) / 25.0
    rates = {r["method"]: r["avg_query_tokens"] for r in b8["metrics"]}
    methods = {}
    for key in ["M3-Focus (Causal + Rerank)", "M2-causal (Active + Top-3)", "M2-text (Caption Only)"]:
        rate = rates[key.split()[0]]
        saving = rates["M1"] - rate
        methods[key] = {"break_even_queries_per_hour": round(hour / saving, 1),
                        "break_even_queries_per_8min_video": round(video / saving, 1),
                        "query_tokens": round(rate, 1)}
    return {"index_tokens_per_hour": round(hour, 2), "index_tokens_per_video": round(video, 2),
            "m1_tokens_per_query": rates["M1"], "methods": methods}


def plot_fig3_breakeven(cost, b8):
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 2.1), gridspec_kw={"wspace": .26})
    tokens = {r["method"]: r["avg_query_tokens"] for r in b8["metrics"]}
    for ax, unit, xmax, scale, title, xlabel in [
        (axes[0], "hour", 160, 1e6, "A   One hour of video", "Queries per video hour"),
        (axes[1], "video", 21, 1e3, "B   Average test video", "Queries per video"),
    ]:
        index = cost[f"index_tokens_per_{unit}"]
        ax.axhspan(0, 2*index/scale, color="#E1F4EF")
        ax.axhline(0, color=PAL["slate"], lw=1.3)
        ax.text(.025, .88, "Net token savings vs. M1", color="#096652", weight="bold",
                transform=ax.transAxes, fontsize=11)
        for method, hue, marker, style, dx, dy in [
            ("M2-text", "ochre", "s", ":", -40, 15),
            ("M2-causal", "teal", "^", "--", 13, -29),
            ("M3-Focus", "navy", "o", "-", 27, 20),
        ]:
            saving = tokens["M1"] - tokens[method]
            x = np.array([0, xmax])
            ax.plot(x, (x*saving-index)/scale, color=PAL[hue], lw=2.3, ls=style)
            cross = index/saving
            ax.plot(cross, 0, marker, color=PAL[hue], ms=9, mec="white", zorder=4)
            ax.annotate(f"{method}\n{cross:.1f}", (cross, 0), (dx, dy), textcoords="offset points",
                        ha="center", va="center", fontsize=10.5, color=PAL[hue], weight="bold",
                        bbox=dict(fc="white", ec="none", pad=1),
                        arrowprops=dict(arrowstyle="-", color=PAL[hue], shrinkB=5))
        ax.set(xlim=(0, xmax), ylim=(-1.1*index/scale, 1.9*index/scale), xlabel=xlabel,
               ylabel="Tokens (millions)" if unit=="hour" else "Tokens (thousands)")
        ax.set_title(title, loc="left")
    save_fig(fig, "fig3_breakeven_cost")


def plot_fig4_quadrants_and_counting(models):
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 2.55), gridspec_kw={"wspace": .27})
    methods = ["M1", "M2-text", "M2", "M2-causal", "M3-Focus-no-rerank", "M3-Focus"]
    errors = models["8B"]["error_summary"]
    x = np.arange(len(methods))
    base = np.zeros(len(methods))
    for key, label, hue in [
        ("retrieved_and_correct", "Hit, correct", "navy"),
        ("retrieved_but_wrong", "Hit, wrong", "brick"),
        ("missed_but_correct", "Miss, correct", "navy_light"),
        ("missed_and_wrong", "Miss, wrong", "ochre_light"),
    ]:
        counts = np.array([errors[m]["counts"][key] for m in methods])
        bars = left.bar(x, counts, bottom=base, label=label, color=PAL[hue], width=.77,
                        edgecolor="white", linewidth=.7)
        if key.startswith("retrieved"):
            left.bar_label(bars, label_type="center", color="white", fontsize=11, weight="bold")
        base += counts
    left.set_xticks(x, ["M1", "Text", "M2", "Active", "No-RR", "Focus"], fontsize=10.5)
    left.set(ylabel="Questions", ylim=(0, max(base)), yticks=[0, 50, 100, 150])
    left.set_title(f"A   M1: {errors['M1']['counts']['retrieved_but_wrong']} hits with wrong answers", loc="left")
    left.legend(loc="upper center", bbox_to_anchor=(.5, -.15), ncol=2, fontsize=10.8)
    m2, focus = [errors[m]["counts"]["retrieved_and_correct"] for m in ("M2", "M3-Focus")]
    left.text(.0, 1.22, f"8B hits with correct answers: M2 {m2} → M3-Focus {focus}",
              transform=left.transAxes, weight="bold", color=PAL["navy"], fontsize=12)
    x = np.arange(len(models))
    gap = np.zeros(len(models))
    for category, offset, hue, label in [("Counting", -.16, "ochre", "Counting"),
                                        ("Non-Counting", .16, "navy", "Other")]:
        rows = [r for b in models.values() for r in b["qtype"]["M3-Focus"] if r["category"] == category]
        scores = np.array([100*r["accuracy"] for r in rows])
        if category == "Counting":
            coverage, = {r["evidence_hit_rate"] for r in rows}
        gap += scores if offset < 0 else -scores
        ci = np.array([wilson_ci(r["correct"], r["n"]) for r in rows])*100
        right.errorbar(x+offset, scores, yerr=[scores-ci[:, 0], ci[:, 1]-scores],
                       color=PAL[hue], fmt="o" if offset < 0 else "s", capsize=4, lw=2,
                       label=f"{label} (n = {rows[0]['n']})")
    for i, diff in enumerate(gap):
        right.text(i, 83, f"{diff:.1f} pts", ha="center", weight="bold", fontsize=11,
                   color="#993E36" if diff < -20 else PAL["slate"])
    right.set_xticks(x, ["4B", "8B", "30B-A3B", "Gemma 12B"], fontsize=10.5)
    right.set(xlim=(-.55, 3.55), ylabel="QA accuracy (%)", ylim=(0, 92), yticks=[0, 25, 50, 75])
    right.set_title(f"B   {coverage:.0%} coverage on counting items", loc="left")
    right.text(0, 1.22, "M3-Focus still underperforms on counting", transform=right.transAxes,
               color="#993E36", weight="bold", fontsize=12)
    right.legend(loc="upper center", bbox_to_anchor=(.5, -.15), ncol=2, fontsize=10.8)
    save_fig(fig, "fig4_quadrant_breakdown")


def plot_fig5_lookback(b8):
    rows = b8["lookback"]
    buckets = ["0-10s", "10-30s", "30-120s", ">120s"]
    ns = {r["bucket"]: r["n"] for r in rows["M3-Focus"]}
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.0), sharey=True, gridspec_kw={"wspace": .08})
    tied, = {r["accuracy"] for m in ("M1", "M0", "M2-causal", "M3-Focus")
             for r in rows[m] if r["bucket"] == buckets[-1]}
    for ax, field, title in [(axes[0], "accuracy", "A   QA accuracy"),
                             (axes[1], "evidence_hit_rate", "B   Evidence coverage")]:
        ax.axvspan(1.5, 3.15, color="#E0F3EF")
        for i, (method, hue, ls, marker) in enumerate([
            ("M1", "brick", "--", "s"), ("M3-Focus", "navy", "-", "o"),
            ("M2-causal", "teal", "-.", "^"), ("M0", "slate", ":", "D"),
        ]):
            scores = {r["bucket"]: 100*r[field] for r in rows[method]}
            x = np.arange(4) + (i-1.5)*.053
            ys = [scores[b] for b in buckets]
            ax.plot(x, ys, marker=marker, lw=2, ls=ls, color=PAL[hue])
            if ax is axes[0]:
                label_y = [91, 76, 49, 34][i]
                label = method
            else:
                label_y = [101, 85, 37.5, 5][i]
                label = f"{method}  {ys[-1]:g}%"
            ax.annotate(label, (x[-1], ys[-1]), (3.43, label_y), color=PAL[hue], weight="bold",
                        va="center", fontsize=10.6, arrowprops=dict(arrowstyle="-", color=PAL[hue], lw=1.2))
        ax.set_xticks(np.arange(4), [f"{b[:-1]}\n(n = {ns[b]})" for b in buckets], fontsize=11)
        ax.set(ylim=(-5, 108), xlim=(-.23, 5.55), xlabel="Time since evidence ended (seconds)")
        ax.set_title(title, loc="left")
        ax.text(2.32, 14, "Long lookback\n(>30 s)", color="#14685F", ha="center", weight="bold", fontsize=11)
    axes[0].set_ylabel("Rate (%)")
    axes[0].text(3.43, 100*tied, f"All four: {100*tied:g}%",
                 va="center", weight="bold", fontsize=11)
    save_fig(fig, "fig5_lookback_distance")


def plot_fig6_rq2(models):
    fig, (ax, misses) = plt.subplots(1, 2, figsize=(11.8, 3.1),
                                     gridspec_kw={"width_ratios": [2.2, 1], "wspace": .36})
    policies = {m: {r["method"]: r for r in models[m]["rq2_summary"]} for m in MODELS}
    guarded = [p["guarded_rewrite"] for p in policies.values()]
    extra = [100*r["unnecessary_followup_rate"] for r in guarded]
    acc = [100*r["accuracy"] for r in guarded]
    ax.axvspan(97, 104, color="#F9E7E5")
    ax.fill_between([min(extra)-4, max(extra)+4], min(acc)-1.5, max(acc)+1.5, color="#C7EDE0")
    for i, (name, (_, color, marker)) in enumerate(MODELS.items()):
        always = policies[name]["always_append"]
        start = (100*always["unnecessary_followup_rate"], 100*always["accuracy"])
        end = (extra[i], acc[i])
        ax.annotate("", end, start, arrowprops=dict(arrowstyle="-|>", color=color, alpha=.85,
                                                    shrinkA=4, shrinkB=4, lw=2, mutation_scale=14))
        ax.plot(*start, marker, color=color, ms=8, mfc="white", mew=1.8)
        ax.plot(*end, marker, color=color, ms=12 if name=="8B" else 7, mec="white", zorder=4)
        ax.text(103, start[1], ["4B", "8B", "30B", "Gemma"][i], color=color,
                va="center", fontsize=10.5, weight="bold")
    ax.text(1, 69.3, "Guarded C2 sweet spot", color="#116A58", fontsize=12, weight="bold")
    ax.text(1, 66.8, f"{min(acc):.1f}–{max(acc):.1f}% accuracy", color="#116A58", fontsize=11)
    ax.text(1, 64.3, f"{min(extra):.1f}–{max(extra):.1f}% extra asks", color="#116A58", fontsize=11)
    ax.text(100, 70.2, "Always ask", ha="center", weight="bold", color="#993E36", fontsize=11)
    ax.annotate("8B + Gemma", (extra[1], acc[1]), (12, 52.6), ha="center", fontsize=10.5,
                color=PAL["slate"], weight="bold", arrowprops=dict(arrowstyle="-", color=PAL["slate"], shrinkB=6))
    ax.text(97, 47.5, f"8B: {policies['8B']['always_append']['accuracy']:.1%} accuracy",
            ha="right", color="#993E36", weight="bold", fontsize=11)
    ax.set(xlim=(-3, 119), ylim=(46, 72), xticks=[0, 25, 50, 75, 100], yticks=[50, 55, 60, 65, 70],
           xlabel="Extra asks on clear queries (%)", ylabel="Test-28 accuracy (%)")
    ax.set_title(f"A   C2 cuts unnecessary asks by {100-max(extra):.0f}–{100-min(extra):.0f}%", loc="left")
    values = [100*r["missed_ambiguity_rate"] for r in guarded]
    bars = misses.barh(np.arange(4), values, color=[v[1] for v in MODELS.values()], height=.53)
    misses.bar_label(bars, fmt="%.1f%%", padding=4, weight="bold", fontsize=11)
    misses.set_yticks(np.arange(4), ["4B", "8B", "30B-A3B", "Gemma"], fontsize=11)
    misses.set(xlim=(0, 117), xticks=[0, 50, 100], xlabel="Ambiguous queries missed (%)")
    misses.invert_yaxis()
    misses.grid(False)
    misses.grid(axis="x")
    misses.set_title("B   C2 misses most on 4B", loc="left")
    save_fig(fig, "fig6_rq2_clarification")


def sync_deliverable_figures() -> None:
    """Use the same print PDF and PNG for every copy of a figure."""
    for name in REPORT_FIGS:
        for ext in (".pdf", ".png"):
            src = (FIG_DIR / name).with_suffix(ext)
            targets = [ROOT / "deliverables/report/figures"]
            if name in POSTER_FIGS:
                targets.append(ROOT / "deliverables/poster/figures")
            if ext == ".png":
                targets.append(DOCS_OUT.parent / "assets")
            for folder in targets:
                folder.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, folder / src.name)


def build_web_export(
    questions: dict[str, dict[str, Any]],
    bundles: dict[str, dict[str, Any]],
    lookback_out: dict[str, Any],
    qtype_out: dict[str, Any],
    mcnemar_out: dict[str, Any],
    breakeven: dict[str, Any],
    cases_bundle: dict[str, Any],
    cap_metrics: dict[str, Any],
    hier_metrics: dict[str, Any],
) -> None:
    payload = {
        "meta": {
            "split": "groundvqa-c4-short-test-150",
            "videos": 25,
            "questions": 150,
            "counting_questions": 15,
            "non_counting_questions": 135,
            "ambiguity_pairs": 14,
            "ambiguity_questions": 28,
            "video_hours": 3.252639,
            "clips": 398,
            "memory_storage_bytes": 1297573,
            "memory_tokens_per_hour": round(float(bundles["8B"]["cost"]["memory_construction"]["tokens_per_video_hour"]), 2),
            "caption_elapsed_sec": cap_metrics["elapsed_seconds"],
            "hierarchy_elapsed_sec": hier_metrics["elapsed_seconds"],
            "embedding_model": "Qwen/Qwen3-Embedding-0.6B",
        },
        "models": {
            mk: {
                "metrics": b["metrics"],
                "error_summary": b["error_summary"],
                "rq2_summary": b["rq2_summary"],
                "lookback": lookback_out[mk],
                "qtype": qtype_out[mk],
            }
            for mk, b in bundles.items()
        },
        "mcnemar": mcnemar_out,
        "breakeven": breakeven,
        "case_counts": cases_bundle["counts"],
        "curated_replays": cases_bundle["curated_cases"],
        "rq2_replays": cases_bundle["rq2_cases"][:12],
    }
    DOCS_OUT.write_text("window.TEST_BENCHMARK_DATA = " + json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + ";\n", encoding="utf-8")


def main() -> None:
    configure_style()
    questions = load_test_questions()
    clip_mem = {c["clip_id"]: c for c in read_jsonl(RES_DIR / "8b" / "memory" / "clip_memory.jsonl")}
    cap_metrics = json.loads((RES_DIR / "8b" / "memory" / "caption_metrics.json").read_text(encoding="utf-8"))
    hier_metrics = json.loads((RES_DIR / "8b" / "memory" / "hierarchy_metrics.json").read_text(encoding="utf-8"))

    bundles = {
        "4B": load_model_bundle("4B", RES_DIR / "4b" / "rq1_memless", RES_DIR / "4b" / "rq2"),
        "8B": load_model_bundle("8B", RES_DIR / "8b" / "rq1", RES_DIR / "8b" / "rq2"),
        "30B-A3B": load_model_bundle("30B-A3B", RES_DIR / "30b_a3b" / "rq1", RES_DIR / "30b_a3b" / "rq2"),
        "Gemma-3-12B": load_model_bundle("Gemma-3-12B", RES_DIR / "gemma3_12b" / "rq1", RES_DIR / "gemma3_12b" / "rq2"),
    }
    lookback_out, qtype_out, mcnemar_out = compute_breakdowns(questions, bundles)
    cases_bundle = extract_curated_cases(questions, bundles, clip_mem)

    breakeven = compute_breakeven(bundles["8B"])
    summary = {
        "models": {
            mk: {
                "metrics": b["metrics"],
                "error_summary": b["error_summary"],
                "rq2_summary": b["rq2_summary"],
                "lookback": lookback_out[mk],
                "qtype": qtype_out[mk],
            }
            for mk, b in bundles.items()
        },
        "mcnemar": mcnemar_out,
        "breakeven": breakeven,
        "case_counts": cases_bundle["counts"],
    }
    summary_path = RES_DIR / "analysis_summary.json"
    frozen = json.loads(summary_path.read_text(encoding="utf-8"))
    if summary != frozen:
        raise ValueError("Analysis differs from frozen analysis_summary.json; check the inputs before plotting.")
    models = frozen["models"]
    plot_fig1_pareto(models)
    plot_fig2_ablation(models["8B"])
    plot_fig3_breakeven(frozen["breakeven"], models["8B"])
    plot_fig4_quadrants_and_counting(models)
    plot_fig5_lookback(models["8B"])
    plot_fig6_rq2(models)
    sync_deliverable_figures()
    (RES_DIR / "failure_cases.json").write_text(json.dumps(cases_bundle, ensure_ascii=False, indent=2), encoding="utf-8")
    build_web_export(questions, bundles, lookback_out, qtype_out, mcnemar_out, breakeven, cases_bundle, cap_metrics, hier_metrics)
    print("Verified analysis_summary.json; generated failure_cases.json, 6 PDF+PNG figures, and docs/test_benchmark_data.js.")
    print("Break-even:", json.dumps(breakeven, indent=2))
    print("McNemar:", json.dumps(mcnemar_out, indent=2))


if __name__ == "__main__":
    main()
