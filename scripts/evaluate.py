"""Unified evaluation CLI: GroundVQA ablations, AC Focus, EgoLife QA, and Data Audit."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
import math
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from egomemory.clarify import VisualReview, needs_count, select_interval
from egomemory.datasets import (
    evidence_window_hit,
    iter_samples,
    load_clips,
    load_groundvqa_split,
)
from egomemory.egolife import EXPECTED, TABLE5, TABLE6, TABLE7, digest, score as score_egolife, summarize as summarize_egolife
from egomemory.memory import HierarchicalMemoryBank, is_complete_before
from egomemory.retrieval import ClipListwiseReranker, HierarchicalEgoRAG, SemanticEmbeddingClient
from egomemory.service import ACService
from egomemory.strategies import EvidenceSelection, select_m3_focus, visual_readout
from egomemory.video import VideoTimeline, build_clip_manifest
from egomemory.vlm import QwenACAnswerer


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = (len(sorted_vals) - 1) * pct / 100.0
    lo = math.floor(pos)
    hi = min(len(sorted_vals) - 1, math.ceil(pos))
    if lo == hi:
        return float(sorted_vals[lo])
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def _memory_storage_bytes(memory_dir: Path | None) -> int:
    if memory_dir is None:
        return 0
    total = 0
    for name in ("clip_memory.jsonl", "hour_summaries.jsonl", "day_summaries.jsonl"):
        p = memory_dir / name
        if p.exists():
            total += p.stat().st_size
    return total


def _memory_clip_hit(bundle, windows: tuple[tuple[float, float], ...], tolerance: float = 0.5) -> bool:
    if bundle is None or not windows:
        return False
    for clip in getattr(bundle, "clips", ()) or ():
        a, b = float(clip.start_time), float(clip.end_time)
        for s, e in windows:
            if min(b, e + tolerance) > max(a, s - tolerance):
                return True
    return False


def cmd_groundvqa(args: argparse.Namespace) -> None:
    videos = load_groundvqa_split(args.qa_json, split=args.split)
    bank = HierarchicalMemoryBank.from_directory(args.memory_dir) if args.memory_dir else None
    mem_bytes = _memory_storage_bytes(args.memory_dir)
    timelines = {v.video_id: VideoTimeline.from_video(v.video_path) for v in videos}

    semantic = (
        SemanticEmbeddingClient(
            args.output_dir / "emb_cache",
            provider=args.emb_provider,
            model=args.emb_model,
            base_url=args.emb_base_url,
        )
        if (args.semantic_retrieval or args.emb_base_url)
        else None
    )
    reranker = ClipListwiseReranker(
        args.output_dir / "rerank_cache",
        provider=args.provider,
        model=args.model,
        base_url=args.base_url,
    )

    def make_egorag(method: str):
        if bank is None:
            return None
        if method in ("M2", "M2+", "M2-text", "M2-causal"):
            return HierarchicalEgoRAG(
                bank,
                semantic_client=semantic if args.semantic_retrieval else None,
            )
        if method == "M2-hybrid":
            return HierarchicalEgoRAG(
                bank,
                semantic_client=semantic,
                use_rrf=True,
                expand_queries=True,
            )
        if method in ("M2-rerank", "M3-Focus", "M3-Focus+Count", "M3-Focus-no-bg", "M3-Focus-no-tail"):
            return HierarchicalEgoRAG(
                bank,
                semantic_client=semantic,
                reranker=reranker,
                use_rrf=True,
                expand_queries=True,
                anchor_recent=True,
                candidate_pool=8,
            )
        if method == "M3-Focus-no-emb":
            return HierarchicalEgoRAG(
                bank,
                semantic_client=None,
                reranker=reranker,
                use_rrf=False,
                expand_queries=True,
                anchor_recent=True,
                candidate_pool=8,
            )
        if method == "M3-Focus-no-rerank":
            return HierarchicalEgoRAG(
                bank,
                semantic_client=semantic,
                reranker=None,
                use_rrf=True,
                expand_queries=True,
                anchor_recent=True,
            )
        return HierarchicalEgoRAG(bank, semantic_client=semantic)

    answerer_vis_512 = (
        None
        if args.retrieval_only
        else QwenACAnswerer(
            args.output_dir / "ans_cache",
            provider=args.provider,
            model=args.model,
            verify_evidence=not args.no_verify_evidence,
            base_url=args.base_url,
            image_max_side=512,
        )
    )
    answerer_text = (
        None
        if args.retrieval_only
        else QwenACAnswerer(
            args.output_dir / "ans_cache",
            provider=args.provider,
            model=args.model,
            verify_evidence=False,
            base_url=args.base_url,
            image_max_side=512,
        )
    )
    answerer_focus_640 = (
        None
        if args.retrieval_only
        else QwenACAnswerer(
            args.output_dir / "ans_cache",
            provider=args.provider,
            model=args.model,
            verify_evidence=False,
            base_url=args.base_url,
            image_max_side=640,
        )
    )

    ordered_samples = [(v, s) for v in videos for s in v.samples]
    preds: list[dict] = []
    metrics_rows: list[dict] = []
    error_summary: dict[str, dict] = {}
    query_costs: dict[str, dict] = {}

    for method in args.methods:
        egorag = make_egorag(method)
        if method == "M2-text":
            ans_client = answerer_text
        elif method in ("M2-causal", "M2-hybrid", "M2-rerank"):
            ans_client = answerer_text  # consolidated single-call answer without verify_clip
        elif method.startswith("M3-"):
            ans_client = answerer_focus_640
        else:
            ans_client = answerer_vis_512

        base_mode = "M3-Focus" if method == "M3-Focus+Count" else ("M3-Focus" if method == "M3-Focus-no-emb" or method == "M3-Focus-no-rerank" else method)

        def eval_one(pair: tuple) -> dict:
            video, sample = pair
            q, truth = sample.public, sample.ground_truth
            tl = timelines[video.video_id]
            svc = ACService(video.video_id, tl, egorag=egorag, answerer=ans_client)
            t_ret0 = time.perf_counter()
            sel = svc.select_evidence(q.query_time, q.question, mode=base_mode)
            ret_wall_ms = round((time.perf_counter() - t_ret0) * 1000.0, 2)

            extra_in = 0
            extra_out = 0
            extra_ms = 0
            if sel.evidence_bundle is not None:
                extra_in += int(sel.evidence_bundle.trace.get("rerank_input_tokens", 0) or 0)
                extra_out += int(sel.evidence_bundle.trace.get("rerank_output_tokens", 0) or 0)
                extra_ms += int(sel.evidence_bundle.trace.get("rerank_latency_ms", 0) or 0)

            # Optional causal counting specialist
            if method == "M3-Focus+Count" and needs_count(q.question) and ans_client is not None:
                review = VisualReview(
                    tl,
                    args.output_dir / "count_cache",
                    provider=args.provider,
                    model=args.model,
                    base_url=args.base_url,
                )
                try:
                    bounds, loc_parsed = review.locate_count(q)
                    cnt_pts = select_interval(tl, q.query_time, bounds, count=32)
                    cnt_res = review.count_events(q, bounds, count=32)
                    merged_pts = sorted({*cnt_pts, *tl.sample_uniform(tl.start, min(tl.end, q.query_time), 4)})
                    merged_pts = [t for t in merged_pts if t <= q.query_time + 1e-6][:32]
                    sel = EvidenceSelection(
                        strategy="M3-Focus+Count",
                        point_timestamps=merged_pts,
                        interval_timestamps=[bounds, *sel.interval_timestamps],
                        evidence_bundle=sel.evidence_bundle,
                        trace={**sel.trace, "count_bounds": bounds, "specialist_count": cnt_res["count"]},
                    )
                    # Add locate tokens
                    extra_ms += int(loc_parsed.get("latency_ms", 0) or 0)
                except Exception:
                    pass

            ok_time = all(t <= q.query_time + 1e-6 for t in sel.point_timestamps)
            if sel.evidence_bundle is not None:
                ok_time = ok_time and all(
                    is_complete_before(c.date, c.end_time, "DAY1", q.query_time)
                    for c in sel.evidence_bundle.clips
                )
            hit = evidence_window_hit(sel, truth.temporal_windows, tolerance=0.5)
            mem_hit = _memory_clip_hit(sel.evidence_bundle, truth.temporal_windows, tolerance=0.5) if sel.evidence_bundle is not None else hit
            ans = None
            err_msg = None
            if ans_client is not None:
                try:
                    ans = ans_client.answer(q.answerer_item(), sel, tl)
                except Exception as exc:
                    err_msg = f"{type(exc).__name__}: {exc}"
            is_valid_ans = bool(ans and ans.answer in ("A", "B", "C", "D"))
            is_correct = bool(is_valid_ans and ans.answer == truth.answer_letter)
            ans_ms = float(ans.latency_ms) if ans else 0.0
            in_tok = (int(ans.input_tokens) if ans else 0) + extra_in
            out_tok = (int(ans.output_tokens) if ans else 0) + extra_out
            ret_ms = ret_wall_ms
            return {
                "method": method,
                "question_id": q.question_id,
                "video_id": q.video_id,
                "predicted": ans.answer if ans else None,
                "gold": truth.answer_letter,
                "correct": is_correct if ans_client else None,
                "valid_answer": is_valid_ans if ans_client else None,
                "target_hit": hit,
                "memory_clip_hit": mem_hit,
                "temporal_valid": ok_time,
                "frames_used": len(sel.point_timestamps),
                "evidence_ids": [c.clip_id for c in sel.evidence_bundle.clips] if sel.evidence_bundle is not None else [],
                "retrieval_ms": round(ret_ms, 2),
                "answer_ms": round(ans_ms + extra_ms, 2),
                "total_ms": round(ret_ms + ans_ms + extra_ms, 2),
                "input_tokens": in_tok,
                "output_tokens": out_tok,
                "total_tokens": in_tok + out_tok,
                "error": err_msg,
            }

        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            method_rows = list(pool.map(eval_one, ordered_samples))

        preds.extend(method_rows)
        n = len(method_rows)
        hits = sum(int(r["target_hit"]) for r in method_rows)
        mem_hits = sum(int(r["memory_clip_hit"]) for r in method_rows)
        valid = sum(int(r["temporal_valid"]) for r in method_rows)
        correct = sum(int(bool(r["correct"])) for r in method_rows)
        valid_ans_count = sum(int(bool(r["valid_answer"])) for r in method_rows)
        ans_errors = (n - valid_ans_count) if ans_client else 0
        e2e_latencies = sorted(float(r["total_ms"]) for r in method_rows)
        ret_avg = sum(float(r["retrieval_ms"]) for r in method_rows) / n if n else 0.0
        ans_avg = sum(float(r["answer_ms"]) for r in method_rows) / n if n else 0.0
        e2e_avg = sum(e2e_latencies) / n if n else 0.0
        total_in = sum(int(r["input_tokens"]) for r in method_rows)
        total_out = sum(int(r["output_tokens"]) for r in method_rows)
        total_tok = total_in + total_out
        avg_tok = total_tok / n if n else 0.0
        avg_frames = sum(int(r["frames_used"]) for r in method_rows) / n if n else 0.0

        quadrants = {
            "retrieved_and_correct": sum(1 for r in method_rows if r["memory_clip_hit"] and r["correct"]),
            "retrieved_but_wrong": sum(1 for r in method_rows if r["memory_clip_hit"] and not r["correct"]),
            "missed_but_correct": sum(1 for r in method_rows if not r["memory_clip_hit"] and r["correct"]),
            "missed_and_wrong": sum(1 for r in method_rows if not r["memory_clip_hit"] and not r["correct"]),
        }
        error_summary[method] = {
            "method": method,
            "questions": n,
            "counts": quadrants,
            "memory_recall_at_3": round(mem_hits / n, 4) if n else 0.0,
            "evidence_hit_rate": round(hits / n, 4) if n else 0.0,
            "answer_accuracy": round(correct / n, 4) if (n and ans_client) else None,
        }
        query_costs[method] = {
            "tokens_per_query": round(avg_tok, 2),
            "total_tokens": total_tok,
            "input_tokens": total_in,
            "output_tokens": total_out,
        }

        metrics_rows.append(
            {
                "experiment": args.experiment,
                "method": method,
                "questions": n,
                "answer_accuracy": round(correct / n, 4) if (n and ans_client) else "",
                "answer_success_rate": round(valid_ans_count / n, 4) if (n and ans_client) else "",
                "accuracy_on_success": round(correct / valid_ans_count, 4) if valid_ans_count else "",
                "memory_recall_at_3": round(mem_hits / n, 4) if n else 0.0,
                "evidence_hit_rate": round(hits / n, 4) if n else 0.0,
                "avg_frames": round(avg_frames, 2),
                "temporal_validity": round(valid / n, 4) if n else 1.0,
                "avg_retrieval_latency_ms": round(ret_avg, 2),
                "avg_answer_latency_ms": round(ans_avg, 2) if ans_client else "",
                "median_latency_ms": round(_percentile(e2e_latencies, 50.0), 2),
                "p95_latency_ms": round(_percentile(e2e_latencies, 95.0), 2),
                "avg_end_to_end_latency_ms": round(e2e_avg, 2),
                "avg_query_tokens": round(avg_tok, 2) if ans_client else "",
                "total_input_tokens": total_in if ans_client else "",
                "total_output_tokens": total_out if ans_client else "",
                "answer_errors": ans_errors if ans_client else "",
                "memory_storage_bytes": 0 if method in ("M0", "M1") else mem_bytes,
            }
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "predictions.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in preds) + "\n", encoding="utf-8"
    )
    _write_csv(args.output_dir / "metrics.csv", metrics_rows)
    (args.output_dir / "error_summary.json").write_text(
        json.dumps(error_summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    video_hours = round(sum(v.duration for v in videos) / 3600.0, 6)
    mem_construction: dict = {}
    if args.memory_dir:
        cap_path = args.memory_dir / "caption_metrics.json"
        hier_path = args.memory_dir / "hierarchy_metrics.json"
        cap = json.loads(cap_path.read_text(encoding="utf-8")) if cap_path.exists() else {}
        hier = json.loads(hier_path.read_text(encoding="utf-8")) if hier_path.exists() else {}
        c_in = int(cap.get("caption_input_tokens", 0) or 0)
        c_out = int(cap.get("caption_output_tokens", 0) or 0)
        h_in = int(hier.get("summary_input_tokens", 0) or 0)
        h_out = int(hier.get("summary_output_tokens", 0) or 0)
        total_build_tok = c_in + c_out + h_in + h_out
        mem_construction = {
            "caption_input_tokens": c_in,
            "caption_output_tokens": c_out,
            "caption_elapsed_seconds": cap.get("elapsed_seconds"),
            "clips_total": cap.get("clips"),
            "clips_ok": cap.get("clips_ok"),
            "clips_error": cap.get("clips_error"),
            "summary_input_tokens": h_in,
            "summary_output_tokens": h_out,
            "summary_elapsed_seconds": hier.get("elapsed_seconds"),
            "input_tokens": c_in + h_in,
            "output_tokens": c_out + h_out,
            "video_hours": video_hours,
            "tokens_per_video_hour": round(total_build_tok / video_hours, 2) if video_hours > 0 else 0.0,
        }

    cost_metrics = {
        "memory_construction": mem_construction,
        "memory_storage_bytes": mem_bytes,
        "semantic_retrieval": {
            "enabled": bool(semantic is not None),
            "model": args.emb_model if semantic is not None else None,
        },
        "query_time": query_costs,
    }
    (args.output_dir / "cost_metrics.json").write_text(
        json.dumps(cost_metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(metrics_rows, indent=2))


def cmd_focus(args: argparse.Namespace) -> None:
    samples = list(iter_samples(load_groundvqa_split(args.dev, split="dev")))
    routes = json.loads(args.routes.read_text(encoding="utf-8"))
    modes = ("M0", "M1", "M2-Frames", "M2-Focus", "M2-Dual")
    rows = []
    for idx, (sample, route) in enumerate(zip(samples, routes, strict=True), 1):
        q, truth = sample.public, sample.ground_truth
        tl = VideoTimeline.from_video(q.video_path)
        svc = ACService(q.video_id, tl)
        for mode in modes:
            if mode in ("M0", "M1"):
                sel = svc.select_evidence(q.query_time, q.question, mode)
            else:
                sel = visual_readout(
                    tl,
                    q.query_time,
                    q.question,
                    route["spans"],
                    focus=(mode != "M2-Frames"),
                    initial=route["initial"] if mode == "M2-Dual" else (),
                )
            if any(t > q.query_time + 1e-6 for t in sel.point_timestamps):
                raise ValueError(f"Future frame leaked in {q.question_id} ({mode})")
            inside = sum(
                any(a <= t <= b for a, b in truth.temporal_windows)
                for t in sel.point_timestamps
            )
            rows.append({"index": idx, "method": mode, "frames": len(sel.point_timestamps), "inside": inside, "hit": int(inside > 0)})
    _write_csv(args.out / "coverage_check.csv", rows)
    print(f"Validated {len(samples)} questions across {len(modes)} modes -> {args.out / 'coverage_check.csv'}")


def cmd_egolife(args: argparse.Namespace) -> None:
    annotations = (args.annotations or args.root) / "EgoLifeQA/EgoLifeQA_A1_JAKE.json"
    inventory = json.loads((args.root / "inventory.json").read_bytes())
    if digest(inventory) != EXPECTED:
        raise ValueError("Unrecognized public dataset inventory")
    gold = {str(g["ID"]): g for g in json.loads(annotations.read_bytes())}
    table = {c["id"]: c for c in load_clips(args.root)}
    for run_dir in args.runs:
        meta = json.loads((run_dir / "run.json").read_bytes())
        preds = [json.loads(line) for line in (run_dir / "predictions.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
        rows = [score_egolife(gold[p["id"]], p, table, meta["kind"]) for p in preds]
        results = [summarize_egolife(rows, "All", TABLE5["All"])]
        for key, mapping in (("category", TABLE5), ("age", TABLE6)):
            for value, ref in mapping.items():
                if value != "All":
                    subset = [r for r in rows if r[key] == value]
                    if subset:
                        results.append(summarize_egolife(subset, value, ref))
        _write_csv(run_dir / "metrics.csv", results)
        print(run_dir.name, results[0])


def cmd_audit(args: argparse.Namespace) -> None:
    summaries = {}
    for split, path in (("dev", args.dev_json), ("test", args.test_json)):
        videos = load_groundvqa_split(path, split=split)
        clips = sum(
            len(build_clip_manifest(VideoTimeline.from_video(v.video_path), v.video_id, "DAY1"))
            for v in videos
        )
        questions = [s for v in videos for s in v.samples]
        summaries[split] = {
            "videos": len(videos),
            "questions": len(questions),
            "video_hours": round(sum(v.duration for v in videos) / 3600, 4),
            "native_30s_clips": clips,
        }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "dataset_audit.json").write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    print(json.dumps(summaries, indent=2))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_gvqa = sub.add_parser("groundvqa", help="Evaluate GroundVQA modes and ablations")
    p_gvqa.add_argument("--qa-json", type=Path, required=True)
    p_gvqa.add_argument("--split")
    p_gvqa.add_argument("--memory-dir", type=Path)
    p_gvqa.add_argument("--output-dir", type=Path, required=True)
    p_gvqa.add_argument("--methods", nargs="+", default=["M0", "M1", "M2"])
    p_gvqa.add_argument("--experiment", default="test-qwen3-vl-8b")
    p_gvqa.add_argument("--provider", default="siliconflow")
    p_gvqa.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct")
    p_gvqa.add_argument("--base-url")
    p_gvqa.add_argument("--emb-provider", default="local")
    p_gvqa.add_argument("--emb-model", default="Qwen/Qwen3-Embedding-0.6B")
    p_gvqa.add_argument("--emb-base-url")
    p_gvqa.add_argument("--workers", type=int, default=4)
    p_gvqa.add_argument("--no-verify-evidence", action="store_true")
    p_gvqa.add_argument("--semantic-retrieval", action="store_true")
    p_gvqa.add_argument("--retrieval-only", action="store_true")
    p_gvqa.set_defaults(func=cmd_groundvqa)

    p_focus = sub.add_parser("focus", help="Validate/evaluate AC Focus readout policies")
    p_focus.add_argument("dev", type=Path)
    p_focus.add_argument("--routes", type=Path, default=ROOT / "results/ac_focus/routes.json")
    p_focus.add_argument("--out", type=Path, default=ROOT / ".official-cache/focus")
    p_focus.set_defaults(func=cmd_focus)

    p_ego = sub.add_parser("egolife", help="Offline scorer for EgoLifeQA Jake runs")
    p_ego.add_argument("--root", type=Path, default=ROOT / ".official-cache/jake")
    p_ego.add_argument("--annotations", type=Path)
    p_ego.add_argument("runs", nargs="+", type=Path)
    p_ego.set_defaults(func=cmd_egolife)

    p_audit = sub.add_parser("audit", help="Audit GroundVQA splits without model inference")
    p_audit.add_argument("--dev-json", type=Path, required=True)
    p_audit.add_argument("--test-json", type=Path, required=True)
    p_audit.add_argument("--output-dir", type=Path, required=True)
    p_audit.set_defaults(func=cmd_audit)

    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
