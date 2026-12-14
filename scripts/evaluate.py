"""Unified evaluation CLI: GroundVQA (M0/M1/M2/M2+), AC Focus, EgoLife QA, and Data Audit."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from egomemory.datasets import (
    evidence_window_hit,
    iter_samples,
    load_clips,
    load_groundvqa_split,
)
from egomemory.egolife import EXPECTED, TABLE5, TABLE6, TABLE7, digest, score as score_egolife, summarize as summarize_egolife
from egomemory.memory import HierarchicalMemoryBank, is_complete_before
from egomemory.retrieval import HierarchicalEgoRAG, SemanticEmbeddingClient
from egomemory.service import ACService
from egomemory.strategies import visual_readout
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


def cmd_groundvqa(args: argparse.Namespace) -> None:
    videos = load_groundvqa_split(args.qa_json, split=args.split)
    bank = HierarchicalMemoryBank.from_directory(args.memory_dir) if args.memory_dir else None
    semantic = SemanticEmbeddingClient(args.output_dir / "emb_cache") if args.semantic_retrieval else None
    egorag = HierarchicalEgoRAG(bank, semantic_client=semantic) if bank else None
    answerer = (
        None
        if args.retrieval_only
        else QwenACAnswerer(args.output_dir / "ans_cache", provider=args.provider, model=args.model)
    )

    preds = []
    metrics_rows = []
    for method in args.methods:
        correct = 0
        hits = 0
        valid = 0
        n = 0
        for video in videos:
            tl = VideoTimeline.from_video(video.video_path)
            svc = ACService(video.video_id, tl, egorag=egorag, answerer=answerer)
            for sample in video.samples:
                q, truth = sample.public, sample.ground_truth
                sel = svc.select_evidence(q.query_time, q.question, mode=method)
                ok_time = all(t <= q.query_time + 1e-6 for t in sel.point_timestamps)
                if sel.evidence_bundle is not None:
                    ok_time = ok_time and all(
                        is_complete_before(c.date, c.end_time, "DAY1", q.query_time)
                        for c in sel.evidence_bundle.clips
                    )
                hit = evidence_window_hit(sel, truth.temporal_windows, tolerance=0.5)
                ans = answerer.answer(q.answerer_item(), sel, tl) if answerer else None
                is_correct = bool(ans and ans.answer == truth.answer_letter)
                n += 1
                hits += int(hit)
                valid += int(ok_time)
                correct += int(is_correct)
                preds.append(
                    {
                        "method": method,
                        "question_id": q.question_id,
                        "predicted": ans.answer if ans else None,
                        "gold": truth.answer_letter,
                        "correct": is_correct if ans else None,
                        "target_hit": hit,
                        "temporal_valid": ok_time,
                    }
                )
        metrics_rows.append(
            {
                "method": method,
                "questions": n,
                "answer_accuracy": round(correct / n, 4) if (n and answerer) else "",
                "evidence_recall_at_3": round(hits / n, 4) if n else 0.0,
                "temporal_validity": round(valid / n, 4) if n else 1.0,
            }
        )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "predictions.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in preds) + "\n", encoding="utf-8"
    )
    _write_csv(args.output_dir / "metrics.csv", metrics_rows)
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

    p_gvqa = sub.add_parser("groundvqa", help="Evaluate M0/M1/M2/M2+ on GroundVQA")
    p_gvqa.add_argument("--qa-json", type=Path, required=True)
    p_gvqa.add_argument("--split")
    p_gvqa.add_argument("--memory-dir", type=Path)
    p_gvqa.add_argument("--output-dir", type=Path, required=True)
    p_gvqa.add_argument("--methods", nargs="+", default=["M0", "M1", "M2"])
    p_gvqa.add_argument("--provider", default="siliconflow")
    p_gvqa.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct")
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
