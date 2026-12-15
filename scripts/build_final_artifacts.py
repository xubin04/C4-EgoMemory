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
DELIVERABLE_FIGS = [
    "fig1_pareto_frontier.pdf",
    "fig2_method_ablation.pdf",
    "fig3_breakeven_cost.pdf",
    "fig4_quadrant_breakdown.pdf",
    "fig5_lookback_distance.pdf",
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
    assets = ROOT / "docs" / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    fig.savefig(assets / f"{stem}.png", dpi=2 * 96, bbox_inches="tight")
    plt.close(fig)


def plot_fig1_pareto(bundles: dict[str, dict[str, Any]], tests: dict[str, Any]) -> None:
    """Pair uniform sampling with the most accurate memory readout per model."""
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 2.55), sharey=True, gridspec_kw={"wspace": 0.10})
    for ax, field, title, unit in [
        (axes[0], "avg_query_tokens", "A   Query budget", "Mean tokens per question (thousands)"),
        (axes[1], "median_latency_ms", "B   Response time", "Median latency (seconds, log scale)"),
    ]:
        ax.set_title(title, loc="left")
        ax.set_xlabel(unit, labelpad=4)
        points = []
        for key, (name, color, marker) in MODELS.items():
            rows = {r["method"]: r for r in bundles[key]["metrics"]}
            best = max((r for m, r in rows.items() if m.startswith(("M2", "M3"))),
                       key=lambda r: r["accuracy"])
            xs = [r[field] / 1000 for r in (best, rows["M1"])]
            ys = [r["accuracy"] * 100 for r in (best, rows["M1"])]
            points.extend(zip(xs, ys))
            ax.plot(xs, ys, color=color, lw=2.1, alpha=0.88)
            ax.plot(xs[1], ys[1], marker, ms=8, color=color, mfc="white", mew=1.8)
            ax.plot(xs[0], ys[0], marker, ms=9, color=color, mec="white",
                    label=name if ax is axes[0] else None)
        # Only the eight plotted operating points enter this frontier.
        front = []
        for x, y in sorted(points, key=lambda xy: (xy[0], -xy[1])):
            if not front or y > front[-1][1]:
                front.append((x, y))
        ax.plot(*zip(*front), color=PAL["slate"], lw=1.25, ls=(0, (3, 2)), zorder=1)
        ax.annotate("Better", xy=(.045, .51), xytext=(.14, .24), xycoords="axes fraction",
                    ha="center", color=PAL["slate"], weight="bold", fontsize=11,
                    arrowprops=dict(arrowstyle="-|>", color=PAL["slate"], lw=1.4))
        ax.set_ylim(41.5, 62.5)
        ax.set_yticks([44, 48, 52, 56, 60])
    axes[0].set(xlim=(1, 19), xticks=[3, 6, 9, 12, 15, 18], ylabel="QA accuracy (%)")
    axes[1].set(xscale="log", xlim=(0.55, 270))
    axes[1].set_xticks([1, 3, 10, 30, 100, 200], ["1", "3", "10", "30", "100", "200"])
    axes[1].minorticks_off()
    fig.text(.52, 1.065, "Open: M1 (64 frames)      Filled: best memory method      Dashed: Pareto frontier",
             ha="center", weight="bold", fontsize=12, color=PAL["slate"])
    for i, key in enumerate(["8B", "30B-A3B", "4B", "Gemma-3-12B"]):
        name, color, marker = MODELS[key]
        rows = {r["method"]: r for r in bundles[key]["metrics"]}
        m1 = rows["M1"]
        best = max((r for m, r in rows.items() if m.startswith(("M2", "M3"))),
                   key=lambda r: r["accuracy"])
        gain = (best["accuracy"] - m1["accuracy"]) * 100
        lat = m1["median_latency_ms"] / best["median_latency_ms"]
        tok = m1["avg_query_tokens"] / best["avg_query_tokens"]
        detail = f"{lat:.1f}× lat"
        if key == "8B":
            detail = f"{tok:.1f}× tok · " + detail
        if key == "4B":
            detail = f"p = {tests['4b_M3_Focus_vs_M1']['p_value']:.3f}"
        x, y = .055 + .484 * (i % 2), -.20 - .13 * (i // 2)
        fig.add_artist(plt.Rectangle((x, y - .055), .47, .11, transform=fig.transFigure,
                                     facecolor=color, alpha=.08, lw=0))
        fig.add_artist(plt.Line2D([x + .019], [y], marker=marker, ms=8, color=color,
                                  transform=fig.transFigure))
        fig.text(x + .036, y, name, va="center", weight="bold", fontsize=11)
        fig.text(x + .452, y, f"+{gain:.1f} pts · {detail}", va="center", ha="right", fontsize=11)
    save_fig(fig, "fig1_pareto_frontier")


def plot_fig2_ablation(dev_base: list[dict[str, Any]], dev_abl: list[dict[str, Any]], b8: dict[str, Any]) -> None:
    dev = {r["method"]: float(r["answer_accuracy"]) for r in dev_base + dev_abl}
    test = {r["method"]: r["accuracy"] for r in b8["metrics"]}
    methods = {
        "M0": "Current\nframe", "M2-text": "Captions\nonly", "M1": "Uniform\n64 frames",
        "M2": "Completed\nclips", "M2-causal": "Active\nclip",
        "M3-Focus-no-rerank": "Focus w/o\nreranking", "M3-Focus": "Focus with\nreranking",
    }
    fig, ax = plt.subplots(figsize=(10.2, 2.87))
    x = np.arange(len(methods))
    for split, offset, label, color in [
        (dev, -0.20, "Development (n = 20)", PAL["navy_light"]),
        (test, 0.20, "Frozen test (n = 150)", PAL["navy"]),
    ]:
        bars = ax.bar(x + offset, [100 * split[m] for m in methods], 0.38, label=label, color=color)
        ax.bar_label(bars, fmt="%.1f", padding=2, fontsize=10.5)
    ax.set_xticks(x, list(methods.values()), fontsize=11)
    ax.set(ylabel="QA accuracy (%)", ylim=(0, 85))
    ax.set_title("Qwen3-VL-8B", loc="left")
    ax.legend(loc="lower right", ncol=2, bbox_to_anchor=(1, 1))
    save_fig(fig, "fig2_method_ablation")


def plot_fig3_breakeven(b8: dict[str, Any]) -> dict[str, Any]:
    construction = b8["cost"]["memory_construction"]
    i_hour = float(construction["tokens_per_video_hour"])
    i_video = (construction["input_tokens"] + construction["output_tokens"]) / 25.0
    tokens = {r["method"]: r["avg_query_tokens"] for r in b8["metrics"]}
    # Keep the existing summary keys independent of the shorter printed legend.
    curves = [
        ("M1", "M1 (Zero-Index 64-Frame)", "brick", "--", None),
        ("M3-Focus", "M3-Focus (Causal + Rerank)", "navy", "-", "o"),
        ("M2-causal", "M2-causal (Active + Top-3)", "teal", "-.", "^"),
        ("M2-text", "M2-text (Caption Only)", "ochre", ":", "s"),
    ]
    breakeven = {}
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 1.66), gridspec_kw={"wspace": 0.34})
    for method, key, hue, style, marker in curves:
        rate = tokens[method]
        saving = tokens["M1"] - rate
        if saving > 0:
            breakeven[key] = {
                "break_even_queries_per_hour": round(i_hour / saving, 1),
                "break_even_queries_per_8min_video": round(i_video / saving, 1),
                "query_tokens": round(rate, 1),
            }
        for ax, index, xmax, scale in [(axes[0], i_hour, 150, 1e6), (axes[1], i_video, 20, 1e3)]:
            n = np.array([0, xmax])
            build = 0 if method == "M1" else index
            ax.plot(n, (build + n * rate) / scale, color=PAL[hue], ls=style, lw=2,
                    label=method if ax is axes[0] else None)
            ax.set(xlim=(0, xmax), ylim=(0, 1.05 * xmax * tokens["M1"] / scale))
            if saving > 0:
                crossing = index / saving
                y = crossing * tokens["M1"] / scale
                ax.vlines(crossing, 0, y, color=PAL[hue], lw=1, alpha=.55, ls=":")
                ax.plot(crossing, y, marker, color=PAL[hue], ms=9, mec="white", mew=.9, zorder=4)
                if method == "M3-Focus":
                    ax.axvspan(crossing, xmax, color=PAL["teal"], alpha=.065, lw=0)
                dx, dy = {"M2-text": (-6, -19), "M2-causal": (27, -24), "M3-Focus": (-15, 15)}[method]
                ax.annotate(f"{crossing:.1f}", (crossing, y), xytext=(dx, dy), ha="center",
                            va="center", textcoords="offset points", fontsize=12, weight="bold",
                            bbox=dict(fc="white", ec="none", pad=1.2),
                            arrowprops={"arrowstyle": "-", "color": PAL["gray"], "shrinkB": 5})
    axes[0].set(xlabel="Queries per video hour", ylabel="Tokens (millions)", xticks=[0, 50, 100, 150],
                yticks=[0, .5, 1, 1.5])
    axes[1].set(xlabel="Queries per video", ylabel="Tokens (thousands)", xticks=[0, 5, 10, 15, 20])
    axes[0].set_title("A   One hour of video", loc="left")
    axes[1].set_title("B   Average test video", loc="left")
    fig.legend(loc="lower center", ncol=4, bbox_to_anchor=(0.5, 1.01))
    save_fig(fig, "fig3_breakeven_cost")
    return {"index_tokens_per_hour": round(i_hour, 2), "index_tokens_per_video": round(i_video, 2),
            "m1_tokens_per_query": tokens["M1"], "methods": breakeven}


def plot_fig4_quadrants_and_counting(bundles: dict[str, dict[str, Any]], qtype_out: dict[str, Any]) -> None:
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 1.79), gridspec_kw={"wspace": 0.31})
    methods = ["M1", "M2-text", "M2", "M2-causal", "M3-Focus-no-rerank", "M3-Focus"]
    errors = bundles["8B"]["error_summary"]
    x = np.arange(len(methods))
    base = np.zeros(len(methods))
    for key, label, hue, hatch in [
        ("retrieved_and_correct", "Hit, correct", "navy", ""),
        ("missed_but_correct", "Miss, correct", "navy_light", "///"),
        ("retrieved_but_wrong", "Hit, wrong", "brick", ""),
        ("missed_and_wrong", "Miss, wrong", "ochre_light", "///"),
    ]:
        counts = np.array([errors[m]["counts"][key] for m in methods])
        bars = left.bar(x, counts, bottom=base, label=label, color=PAL[hue], width=0.76,
                        hatch=hatch, edgecolor="white", linewidth=0.7)
        if key == "retrieved_and_correct":
            left.bar_label(bars, label_type="center", color="white", fontsize=11, weight="bold")
        base += counts
    left.set_xticks(x, ["M1", "Text", "M2", "Active", "No RR", "Focus"], fontsize=10.5)
    left.set(ylabel="Questions", ylim=(0, 150), yticks=[0, 50, 100, 150])
    left.set_title("A   Retrieval and answers (8B)", loc="left")
    left.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, handlelength=1.3)

    x = np.arange(len(MODELS))
    for category, offset, color, label in [
        ("Counting", -0.22, "ochre", "Counting (n = 15)"),
        ("Non-Counting", 0.22, "navy", "Other (n = 135)"),
    ]:
        scores = [100 * r["accuracy"] for m in MODELS for r in qtype_out[m]["M3-Focus"]
                  if r["category"] == category]
        ci = np.array([wilson_ci(r["correct"], r["n"]) for m in MODELS
                       for r in qtype_out[m]["M3-Focus"] if r["category"] == category]) * 100
        bars = right.bar(x + offset, scores, 0.35, label=label, color=PAL[color])
        right.errorbar(x + offset, scores, yerr=[scores - ci[:, 0], ci[:, 1] - scores],
                       color=PAL["ink"], fmt=".", capsize=3.5, lw=1.35)
        for rect, score, upper in zip(bars, scores, ci[:, 1]):
            right.text(rect.get_x() + rect.get_width()/2, upper + 3.5, f"{score:.1f}", ha="center",
                       fontsize=10, color=PAL["ink"], weight="bold")
    right.set_xticks(x, ["4B", "8B", "30B-A3B", "Gemma 12B"], fontsize=10.5)
    right.set(ylabel="QA accuracy (%)", ylim=(0, 95), yticks=[0, 25, 50, 75])
    right.set_title("B   Counting with M3-Focus", loc="left")
    right.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), handlelength=1.3)
    save_fig(fig, "fig4_quadrant_breakdown")


def plot_fig5_lookback(lookback_out: dict[str, Any]) -> None:
    buckets = ["0-10s", "10-30s", "30-120s", ">120s"]
    b8 = lookback_out["8B"]
    ns = {r["bucket"]: r["n"] for r in b8["M3-Focus"]}
    x = np.arange(len(buckets))
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.22), sharey=True, gridspec_kw={"wspace": 0.13})
    for ax, field, title in [
        (axes[0], "accuracy", "A   QA accuracy"),
        (axes[1], "evidence_hit_rate", "B   Evidence coverage"),
    ]:
        for method, label, hue, ls, marker in [
            ("M0", "Current frame", "gray", ":", "D"),
            ("M1", "Uniform (64 frames)", "brick", "--", "s"),
            ("M2-causal", "M2-causal", "teal", "-.", "^"),
            ("M3-Focus", "M3-Focus", "navy", "-", "o"),
        ]:
            scores = {r["bucket"]: 100 * r[field] for r in b8[method]}
            shift = {"M0": -.15, "M1": -.05, "M2-causal": .05, "M3-Focus": .15}[method]
            ax.plot(x + shift, [scores[b] for b in buckets], marker=marker, lw=2, ls=ls, color=PAL[hue],
                    label=label if ax is axes[0] else None)
        ax.set_xticks(x, [f"{b[:-1]}\n(n = {ns[b]})" for b in buckets], fontsize=11)
        ax.axvspan(len(x) - 1.5, len(x) - .6, color=PAL["ochre"], alpha=.09, lw=0)
        ax.set(ylim=(-4, 105), xlim=(-.35, len(x)-.6), xlabel="Time since evidence ended (seconds)")
        ax.set_title(title, loc="left")
    axes[0].set_ylabel("Rate (%)")
    fig.legend(loc="lower center", ncol=4, bbox_to_anchor=(0.51, 1.02))
    save_fig(fig, "fig5_lookback_distance")


def plot_fig6_rq2(bundles: dict[str, dict[str, Any]]) -> None:
    # Aligned categories keep equal scores and zero follow-up rates visible.
    policies = ["guess", "always_append", "guarded_rewrite", "grounded_guarded"]
    x = np.arange(len(policies))
    fig, axes = plt.subplots(1, 2, figsize=(10, 1.78), gridspec_kw={"wspace": 0.27})
    for ax, field, title, limits in [
        (axes[0], "accuracy", "A   QA accuracy (28 questions)", (44, 72)),
        (axes[1], "unnecessary_followup_rate", "B   Follow-ups on 14 clear queries", (-6, 106)),
    ]:
        for i, (mk, (label, color, marker)) in enumerate(MODELS.items()):
            values = {r["method"]: r[field] * 100 for r in bundles[mk]["rq2_summary"]}
            ax.plot(x + (i - 1.5) * 0.17, [values[p] for p in policies], marker, color=color,
                    ms=8, mec="white", mew=0.6, label=label if ax is axes[0] else None)
        ax.set_xticks(x, ["Guess", "Always", "Guarded", "Grounded"], fontsize=11)
        ax.set(ylim=limits, xlim=(-0.5, 3.5), ylabel="Rate (%)")
        ax.set_title(title, loc="left", fontsize=12.5)
        ax.axvspan(1.53, 2.47, color=PAL["ochre_light"], alpha=0.27, lw=0, zorder=0)
        guarded = [100 * r[field] for mk in MODELS for r in bundles[mk]["rq2_summary"]
                   if r["method"] == "guarded_rewrite"]
        ax.text(2, max(guarded) + .11 * (limits[1]-limits[0]),
                f"{min(guarded):.1f}–{max(guarded):.1f}%", ha="center", weight="bold", fontsize=11.5,
                color=PAL["ink"])
        ax.get_xticklabels()[2].set_weight("bold")
    fig.legend(loc="lower center", ncol=4, bbox_to_anchor=(0.51, 1.01), handlelength=1)
    save_fig(fig, "fig6_rq2_clarification")


def sync_deliverable_figures() -> None:
    """Copy deliverable PDF figures into poster/ and report/ figures/ directories for Overleaf portability."""
    for sub in ("poster", "report"):
        target_dir = ROOT / "deliverables" / sub / "figures"
        target_dir.mkdir(parents=True, exist_ok=True)
        for name in DELIVERABLE_FIGS:
            src = FIG_DIR / name
            if src.exists():
                shutil.copy2(src, target_dir / name)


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

    dev_base = read_csv_rows(RES_DIR / "dev_ablations" / "rq1" / "metrics.csv")
    dev_abl = read_csv_rows(RES_DIR / "dev_ablations" / "rq1_ablations" / "metrics.csv")

    plot_fig1_pareto(bundles, mcnemar_out)
    plot_fig2_ablation(dev_base, dev_abl, bundles["8B"])
    breakeven = plot_fig3_breakeven(bundles["8B"])
    plot_fig4_quadrants_and_counting(bundles, qtype_out)
    plot_fig5_lookback(lookback_out)
    plot_fig6_rq2(bundles)
    sync_deliverable_figures()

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
    (RES_DIR / "analysis_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (RES_DIR / "failure_cases.json").write_text(json.dumps(cases_bundle, ensure_ascii=False, indent=2), encoding="utf-8")
    build_web_export(questions, bundles, lookback_out, qtype_out, mcnemar_out, breakeven, cases_bundle, cap_metrics, hier_metrics)
    print("Generated analysis_summary.json, failure_cases.json, 6 PDF+PNG figures, and docs/test_benchmark_data.js.")
    print("Break-even:", json.dumps(breakeven, indent=2))
    print("McNemar:", json.dumps(mcnemar_out, indent=2))


if __name__ == "__main__":
    main()
