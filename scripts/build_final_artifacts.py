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
    "fig3_breakeven_cost.pdf",
    "fig4_quadrant_breakdown.pdf",
    "fig5_lookback_distance.pdf",
    "fig6_rq2_clarification.pdf",
]

COUNT_RE = re.compile(r"\b(how many|how often|number of|count)\b", re.I)

# Clean colorblind-safe palette
PAL = {
    "slate": "#475569",
    "muted": "#94a3b8",
    "amber": "#d97706",
    "teal": "#0d9488",
    "blue": "#2563eb",
    "navy": "#1e3a8a",
    "purple": "#7c3aed",
    "rose": "#dc2626",
    "green": "#16a34a",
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
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "axes.edgecolor": "#cbd5e1",
        "axes.linewidth": 0.9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "grid.color": "#e2e8f0",
        "grid.linestyle": "--",
        "grid.linewidth": 0.7,
        "legend.frameon": True,
        "legend.framealpha": 0.92,
        "legend.edgecolor": "#e2e8f0",
    })


def save_fig(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig1_pareto(bundles: dict[str, dict[str, Any]]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.1), sharey=True)
    model_styles = {
        "4B": ("Qwen3-VL-4B (Edge)", PAL["amber"], "s"),
        "8B": ("Qwen3-VL-8B (Mid)", PAL["blue"], "o"),
        "30B-A3B": ("Qwen3-VL-30B-A3B (MoE)", PAL["teal"], "^"),
        "Gemma-3-12B": ("Gemma-3-12B (Cross-Family)", PAL["purple"], "D"),
    }
    short = {
        "M0": "M0",
        "M1": "M1",
        "M2-text": "M2-txt",
        "M2": "M2",
        "M2-causal": "M2c",
        "M3-Focus-no-rerank": "M3-nr",
        "M3-Focus": "M3-F",
    }
    offsets = {
        ("4B", "M0"): (6, -9), ("4B", "M2-text"): (6, -3), ("4B", "M2-causal"): (6, -5),
        ("4B", "M3-Focus-no-rerank"): (-38, -6), ("4B", "M3-Focus"): (6, -7), ("4B", "M1"): (-26, 6),
        ("8B", "M0"): (6, 4), ("8B", "M2-text"): (6, -8), ("8B", "M2"): (6, 4),
        ("8B", "M2-causal"): (-28, 6), ("8B", "M3-Focus-no-rerank"): (-42, 6),
        ("8B", "M3-Focus"): (6, 5), ("8B", "M1"): (-26, -11),
        ("30B-A3B", "M0"): (6, -10), ("30B-A3B", "M2-text"): (6, 6),
        ("30B-A3B", "M2-causal"): (-28, 7), ("30B-A3B", "M3-Focus-no-rerank"): (6, -6),
        ("30B-A3B", "M3-Focus"): (6, 2), ("30B-A3B", "M1"): (6, 3),
        ("Gemma-3-12B", "M0"): (6, -4), ("Gemma-3-12B", "M2-text"): (6, -5),
        ("Gemma-3-12B", "M2-causal"): (-12, -13), ("Gemma-3-12B", "M3-Focus-no-rerank"): (6, -6),
        ("Gemma-3-12B", "M3-Focus"): (-42, 6), ("Gemma-3-12B", "M1"): (-24, 6),
    }

    for ax, xkey, xlabel in [
        (axes[0], "avg_query_tokens", "Mean Query Tokens per Question (log scale)"),
        (axes[1], "median_latency_ms", "Median End-to-End Latency per Question (s, log scale)"),
    ]:
        ax.grid(True, which="major", alpha=0.8)
        for mkey, (label, color, marker) in model_styles.items():
            rows = bundles[mkey]["metrics"]
            xs = [r[xkey] / (1000.0 if xkey == "median_latency_ms" else 1.0) for r in rows]
            ys = [r["accuracy"] * 100.0 for r in rows]
            ax.scatter(xs, ys, label=label if xkey == "avg_query_tokens" else None,
                       color=color, marker=marker, s=62, zorder=4, edgecolors="white", linewidth=0.7)
            for r, x, y in zip(rows, xs, ys):
                dx, dy = offsets.get((mkey, r["method"]), (5, 4))
                ax.annotate(
                    short[r["method"]],
                    (x, y),
                    xytext=(dx, dy),
                    textcoords="offset points",
                    fontsize=7.8,
                    color=color,
                    fontweight="bold" if r["method"] in ("M3-Focus", "M2-causal", "M3-Focus-no-rerank") else "normal",
                )
        ax.set_xscale("log")
        ax.set_xlabel(xlabel)
        ax.set_ylim(34, 64)

    axes[0].set_ylabel("Frozen Test Accuracy (%, n = 150)")
    axes[0].set_title("A. Accuracy vs. Token Budget")
    axes[1].set_title("B. Accuracy vs. Response Latency")
    axes[0].legend(loc="lower right", fontsize=7.6)
    fig.suptitle("Frozen Test 150 Accuracy-Efficiency Pareto Frontier Across 4 Models (2 Families)", fontsize=11.3, fontweight="bold", y=1.02)
    save_fig(fig, "fig1_pareto_frontier")


def plot_fig2_ablation(dev_base: list[dict[str, Any]], dev_abl: list[dict[str, Any]], b8: dict[str, Any]) -> None:
    dev_map = {r["method"]: float(r["answer_accuracy"]) * 100.0 for r in dev_base}
    dev_map.update({r["method"]: float(r["answer_accuracy"]) * 100.0 for r in dev_abl})
    test_map = {r["method"]: r["accuracy"] * 100.0 for r in b8["metrics"]}

    ordered = [
        ("M0", "M0\n1-Frame"),
        ("M2-text", "M2-text\nCaption"),
        ("M1", "M1\n64-Frame"),
        ("M2", "M2\nEgoRAG"),
        ("M2-causal", "M2-causal\n+Active"),
        ("M3-Focus-no-rerank", "M3-Focus\n(no rerank)"),
        ("M3-Focus", "M3-Focus\n(+Rerank)"),
    ]
    labels = [x[1] for x in ordered]
    dev_vals = [dev_map[x[0]] for x in ordered]
    test_vals = [test_map[x[0]] for x in ordered]

    x = np.arange(len(ordered))
    w = 0.36
    fig, ax = plt.subplots(figsize=(9.6, 3.8))
    ax.grid(True, axis="y", alpha=0.8)
    b1 = ax.bar(x - w / 2, dev_vals, w, label="Dev Set (n = 20, design split)", color=PAL["muted"], edgecolor="white")
    b2 = ax.bar(x + w / 2, test_vals, w, label="Frozen Test Set (n = 150, unseen)", color=PAL["blue"], edgecolor="white")
    b2[-1].set_color(PAL["teal"])

    for bar in b1:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.0, f"{bar.get_height():.1f}", ha="center", va="bottom", fontsize=7.8, color="#475569")
    for bar in b2:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.0, f"{bar.get_height():.1f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#0f172a")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("Answer Accuracy (%)")
    ax.set_ylim(0, 80)
    ax.set_title("Qwen3-VL-8B Method Progression: Development Split vs. Frozen Test Split", pad=10)
    ax.legend(loc="upper left", fontsize=8.5)
    save_fig(fig, "fig2_method_ablation")


def plot_fig3_breakeven(b8: dict[str, Any]) -> dict[str, Any]:
    cost = b8["cost"]
    i_hour = float(cost["memory_construction"]["tokens_per_video_hour"])  # 647948.02
    qmap = {r["method"]: r["avg_query_tokens"] for r in b8["metrics"]}
    l_m1 = qmap["M1"]

    ns = np.linspace(0, 140, 281)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.9))
    for ax in (ax1, ax2):
        ax.grid(True, alpha=0.8)

    curves = [
        ("M1 (Zero-Index 64-Frame)", 0.0, l_m1, PAL["rose"], "--"),
        ("M3-Focus (Causal + Rerank)", i_hour, qmap["M3-Focus"], PAL["blue"], "-"),
        ("M2-causal (Active + Top-3)", i_hour, qmap["M2-causal"], PAL["teal"], "-"),
        ("M2-text (Caption Only)", i_hour, qmap["M2-text"], PAL["amber"], "-."),
    ]
    breakeven = {}
    # Scale for single 8-min video (~86.4k index tokens) vs 1 video-hour (647.9k index tokens)
    i_video = (cost["memory_construction"]["input_tokens"] + cost["memory_construction"]["output_tokens"]) / 25.0

    for label, idx_h, r_tok, color, ls in curves:
        ax1.plot(ns, (idx_h + ns * r_tok) / 1e6, label=label, color=color, linestyle=ls, linewidth=2.0)
        idx_v = 0.0 if idx_h == 0.0 else i_video
        ax2.plot(ns[:60], (idx_v + ns[:60] * r_tok) / 1e3, color=color, linestyle=ls, linewidth=2.0)
        if idx_h > 0 and l_m1 > r_tok:
            n_star_hr = idx_h / (l_m1 - r_tok)
            n_star_vid = i_video / (l_m1 - r_tok)
            breakeven[label] = {
                "break_even_queries_per_hour": round(n_star_hr, 1),
                "break_even_queries_per_8min_video": round(n_star_vid, 1),
                "query_tokens": round(r_tok, 1),
            }
            ax1.scatter([n_star_hr], [(idx_h + n_star_hr * r_tok) / 1e6], color=color, zorder=5, s=42)
            ax1.annotate(f"N*={n_star_hr:.1f}", (n_star_hr, (idx_h + n_star_hr * r_tok) / 1e6), xytext=(4, -10), textcoords="offset points", fontsize=8, color=color, fontweight="bold")
            if n_star_vid <= 29:
                ax2.scatter([n_star_vid], [(idx_v + n_star_vid * r_tok) / 1e3], color=color, zorder=5, s=42)
                ax2.annotate(f"N*={n_star_vid:.1f}", (n_star_vid, (idx_v + n_star_vid * r_tok) / 1e3), xytext=(4, -10), textcoords="offset points", fontsize=8, color=color, fontweight="bold")

    ax1.set_title("A. Amortization per Video-Hour (648k build tok/h)")
    ax1.set_xlabel("Queries N Issued Over One Video-Hour")
    ax1.set_ylabel("Cumulative Tokens (Millions)")
    ax1.legend(loc="upper left", fontsize=7.8)

    ax2.set_title("B. Amortization per 8-Min Video (~84.3k build tok)")
    ax2.set_xlabel("Queries N Issued on One Clip (~8 min)")
    ax2.set_ylabel("Cumulative Tokens (Thousands)")
    ax2.set_xlim(0, 26)
    ax2.set_ylim(0, 340)

    fig.suptitle("Offline Memory Indexing Break-Even Analysis (I + N*R vs. M1 Long-Context N*L)", fontsize=11.3, fontweight="bold", y=1.02)
    save_fig(fig, "fig3_breakeven_cost")
    return {"index_tokens_per_hour": round(i_hour, 2), "index_tokens_per_video": round(i_video, 2), "m1_tokens_per_query": l_m1, "methods": breakeven}


def plot_fig4_quadrants_and_counting(bundles: dict[str, dict[str, Any]], qtype_out: dict[str, Any]) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))
    for ax in (ax1, ax2):
        ax.grid(True, axis="y", alpha=0.8)

    # Left: 4-Quadrant Retrieval x Answer for 8B methods
    meths = ["M1", "M2-text", "M2", "M2-causal", "M3-Focus-no-rerank", "M3-Focus"]
    short = ["M1", "M2-txt", "M2", "M2c", "M3-nr", "M3-F"]
    err = bundles["8B"]["error_summary"]
    rc = np.array([err[m]["counts"]["retrieved_and_correct"] for m in meths])
    rw = np.array([err[m]["counts"]["retrieved_but_wrong"] for m in meths])
    mc = np.array([err[m]["counts"]["missed_but_correct"] for m in meths])
    mw = np.array([err[m]["counts"]["missed_and_wrong"] for m in meths])

    x = np.arange(len(meths))
    ax1.bar(x, rc, label="Hit & Correct", color=PAL["teal"], edgecolor="white")
    ax1.bar(x, mc, bottom=rc, label="Miss & Correct (prior/tail)", color="#99f6e4", edgecolor="white")
    ax1.bar(x, rw, bottom=rc + mc, label="Hit & Wrong (VLM failure)", color=PAL["amber"], edgecolor="white")
    ax1.bar(x, mw, bottom=rc + mc + rw, label="Miss & Wrong", color=PAL["rose"], edgecolor="white")
    for i, val in enumerate(rc):
        ax1.text(i, val / 2, str(val), ha="center", va="center", color="white", fontweight="bold", fontsize=8.5)
    ax1.set_xticks(x)
    ax1.set_xticklabels(short, fontsize=8.5)
    ax1.set_ylim(0, 192)
    ax1.set_ylabel("Questions (Total = 150)")
    ax1.set_title("A. 8B Retrieval x Answer Quadrant Breakdown")
    ax1.legend(loc="upper center", fontsize=7.6, ncol=2)

    # Right: Counting vs Non-Counting across all 4 models (best RAG vs M1)
    groups = [
        ("4B\nM1", "4B", "M1"),
        ("4B\nM3-F", "4B", "M3-Focus"),
        ("8B\nM1", "8B", "M1"),
        ("8B\nM3-F", "8B", "M3-Focus"),
        ("30B\nM1", "30B-A3B", "M1"),
        ("30B\nM2c", "30B-A3B", "M2-causal"),
        ("G3-12B\nM1", "Gemma-3-12B", "M1"),
        ("G3-12B\nM3-F", "Gemma-3-12B", "M3-Focus"),
    ]
    c_acc, nc_acc = [], []
    for _, mk, meth in groups:
        rows = {r["category"]: r["accuracy"] * 100.0 for r in qtype_out[mk][meth]}
        c_acc.append(rows["Counting"])
        nc_acc.append(rows["Non-Counting"])

    gx = np.arange(len(groups))
    w = 0.36
    b1 = ax2.bar(gx - w / 2, nc_acc, w, label="Non-Counting (n = 135)", color=PAL["blue"], edgecolor="white")
    b2 = ax2.bar(gx + w / 2, c_acc, w, label="Counting (n = 15)", color=PAL["amber"], edgecolor="white")
    for bars in (b1, b2):
        for bar in bars:
            ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.0, f"{bar.get_height():.0f}", ha="center", va="bottom", fontsize=7.0)
    ax2.set_xticks(gx)
    ax2.set_xticklabels([g[0] for g in groups], fontsize=7.5)
    ax2.set_ylim(0, 84)
    ax2.set_ylabel("Accuracy (%)")
    ax2.set_title("B. Counting vs. Non-Counting Accuracy Across Scales")
    ax2.legend(loc="upper center", fontsize=8.0, ncol=2)

    fig.suptitle("Diagnostic Error Decomposition on Frozen Test 150", fontsize=11.3, fontweight="bold", y=1.02)
    save_fig(fig, "fig4_quadrant_breakdown")


def plot_fig5_lookback(lookback_out: dict[str, Any]) -> None:
    buckets = ["0-10s", "10-30s", "30-120s", ">120s"]
    b8 = lookback_out["8B"]
    ns = {r["bucket"]: r["n"] for r in b8["M3-Focus"]}
    x = np.arange(len(buckets))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.8))
    for ax in (ax1, ax2):
        ax.grid(True, alpha=0.8)

    series = [
        ("M0", "M0 (Current Frame)", PAL["muted"], ":"),
        ("M1", "M1 (64-Frame)", PAL["rose"], "--"),
        ("M2-causal", "M2-causal", PAL["amber"], "-."),
        ("M3-Focus", "M3-Focus", PAL["blue"], "-"),
    ]
    for meth, label, color, ls in series:
        rmap = {r["bucket"]: r for r in b8[meth]}
        accs = [rmap[b]["accuracy"] * 100.0 for b in buckets]
        hits = [rmap[b]["evidence_hit_rate"] * 100.0 for b in buckets]
        ax1.plot(x, accs, marker="o", linewidth=2.0, linestyle=ls, color=color, label=label)
        ax2.plot(x, hits, marker="s", linewidth=2.0, linestyle=ls, color=color, label=label)

    xlabels = [f"{b}\n(n={ns[b]})" for b in buckets]
    for ax in (ax1, ax2):
        ax.set_xticks(x)
        ax.set_xticklabels(xlabels, fontsize=8.5)
        ax.set_ylim(0, 108)
        ax.set_xlabel("Lookback Age (query_time - evidence_end)")

    ax1.set_ylabel("QA Accuracy (%)")
    ax1.set_title("A. 8B Answer Accuracy by Evidence Age")
    ax1.legend(loc="lower left", fontsize=7.8)
    ax2.set_ylabel("Target Window Hit Rate (%)")
    ax2.set_title("B. 8B Evidence Coverage by Evidence Age")
    ax2.legend(loc="center left", bbox_to_anchor=(0.02, 0.42), fontsize=7.8)

    fig.suptitle("Lookback-Distance Sensitivity Analysis (Frozen Test 150, Qwen3-VL-8B)", fontsize=11.3, fontweight="bold", y=1.02)
    save_fig(fig, "fig5_lookback_distance")


def plot_fig6_rq2(bundles: dict[str, dict[str, Any]]) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.1), gridspec_kw={"wspace": 0.25})
    for ax in (ax1, ax2):
        ax.grid(True, alpha=0.8)

    model_styles = {
        "4B": ("Qwen3-VL-4B", PAL["amber"], "s"),
        "8B": ("Qwen3-VL-8B", PAL["blue"], "o"),
        "30B-A3B": ("Qwen3-VL-30B-A3B", PAL["teal"], "^"),
        "Gemma-3-12B": ("Gemma-3-12B", PAL["purple"], "D"),
    }
    pol_short = {
        "guess": "guess",
        "always_append": "always",
        "guarded_rewrite": "guarded",
        "grounded_guarded": "C2+",
    }
    off_map = {
        ("4B", "guess"): (6, -6), ("4B", "always_append"): (-36, -10),
        ("4B", "guarded_rewrite"): (-18, 9), ("4B", "grounded_guarded"): (6, -4),
        ("8B", "guess"): (6, 8), ("8B", "always_append"): (-36, 7),
        ("8B", "guarded_rewrite"): (7, -2), ("8B", "grounded_guarded"): None,
        ("30B-A3B", "guess"): (6, -12), ("30B-A3B", "always_append"): (-36, 7),
        ("30B-A3B", "guarded_rewrite"): (7, 3), ("30B-A3B", "grounded_guarded"): None,
        ("Gemma-3-12B", "guess"): None, ("Gemma-3-12B", "always_append"): (-52, 0),
        ("Gemma-3-12B", "guarded_rewrite"): None, ("Gemma-3-12B", "grounded_guarded"): (6, -13),
    }

    for mk, (label, color, marker) in model_styles.items():
        rows = [r for r in bundles[mk]["rq2_summary"] if r["method"] in pol_short]
        xs = [r["unnecessary_followup_rate"] * 100.0 for r in rows]
        ys = [r["accuracy"] * 100.0 for r in rows]
        ax1.scatter(xs, ys, label=label, color=color, marker=marker, s=64, zorder=4, edgecolors="white", linewidth=0.7)
        for r, xv, yv in zip(rows, xs, ys):
            off = off_map.get((mk, r["method"]))
            if off is None:
                continue
            dx, dy = off
            if mk != "4B" and mk != "Gemma-3-12B" and r["method"] == "guess":
                txt = f"{mk.split('-')[0]} guess/C2+"
            elif mk == "8B" and r["method"] == "guarded_rewrite":
                txt = "8B/G3 guarded"
            elif mk == "4B" and r["method"] == "guess":
                txt = "4B/G3 guess"
            elif mk == "Gemma-3-12B" and r["method"] == "always_append":
                txt = "G3 always"
            elif mk == "Gemma-3-12B":
                txt = f"G3 {pol_short[r['method']]}"
            else:
                txt = pol_short[r["method"]]
            ax1.annotate(txt, (xv, yv), xytext=(dx, dy), textcoords="offset points", fontsize=7.3, color=color,
                         fontweight="bold" if r["method"] == "guarded_rewrite" else "normal")

    ax1.set_xlim(-8, 108)
    ax1.set_ylim(45, 73)
    ax1.set_xlabel("Unnecessary Follow-up Rate on Clear Queries (%, lower better)")
    ax1.set_ylabel("Overall Accuracy (%, n = 28 paired)")
    ax1.set_title("A. Accuracy vs. Follow-up Burden")
    ax1.legend(loc="lower center", fontsize=7.8)

    # Panel B: 8B & 30B breakdown by Ambiguous vs Clear
    policies = ["guess", "always_append", "guarded_rewrite", "grounded_guarded"]
    p_labels = ["Guess\n(C0)", "Always Ask\n(C1)", "Guarded\n(C2)", "Grounded\n(C2+)"]
    r8 = {r["method"]: r for r in bundles["8B"]["rq2_summary"]}
    r30 = {r["method"]: r for r in bundles["30B-A3B"]["rq2_summary"]}
    px = np.arange(len(policies))
    w = 0.2
    ax2.bar(px - 1.5 * w, [r8[p]["ambiguous_accuracy"] * 100 for p in policies], w, label="8B Amb (/14)", color=PAL["blue"], edgecolor="white")
    ax2.bar(px - 0.5 * w, [r8[p]["clear_accuracy"] * 100 for p in policies], w, label="8B Clear (/14)", color="#93c5fd", edgecolor="white")
    ax2.bar(px + 0.5 * w, [r30[p]["ambiguous_accuracy"] * 100 for p in policies], w, label="30B Amb (/14)", color=PAL["teal"], edgecolor="white")
    ax2.bar(px + 1.5 * w, [r30[p]["clear_accuracy"] * 100 for p in policies], w, label="30B Clear (/14)", color="#99f6e4", edgecolor="white")
    ax2.set_xticks(px)
    ax2.set_xticklabels(p_labels, fontsize=8.3)
    ax2.set_ylim(0, 86)
    ax2.set_ylabel("Accuracy (%)")
    ax2.set_title("B. Ambiguous vs. Clear Pair Accuracy (8B vs. 30B-A3B)")
    ax2.legend(loc="upper right", fontsize=7.4, ncol=2)

    fig.suptitle("RQ2 Selective Clarification Evaluation on Frozen Paired Ambiguity Set (n = 28)", fontsize=11.3, fontweight="bold", y=1.02)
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

    plot_fig1_pareto(bundles)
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
