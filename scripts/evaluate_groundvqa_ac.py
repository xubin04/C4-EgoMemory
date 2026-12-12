from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
import time
from typing import Any
from typing import Sequence


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from egomemory.egorag import (
    ClipHit,
    EvidenceBundle,
    EvidenceClip,
    HierarchicalEgoRAG,
    rank_clip_memories,
)
from egomemory.memory_bank import HierarchicalMemoryBank, is_complete_before
from egomemory.qa_answerer import AnswerResult, QwenACAnswerer
from egomemory.qaego4d import evidence_window_hit, iter_samples, load_groundvqa_split
from egomemory.query_rewriter import EgoRAGQueryRewriter
from egomemory.semantic_retrieval import SemanticEmbeddingClient
from egomemory.strategies import EvidenceSelection, select_m0, select_m1, select_m2_egorag
from egomemory.video_reader import VideoTimeline


def flat_clip_selection(
    memory: HierarchicalMemoryBank,
    query: str | Sequence[str],
    video_id: str,
    query_time: float,
    top_k: int = 3,
    semantic_client: SemanticEmbeddingClient | None = None,
) -> EvidenceSelection:
    started = time.perf_counter()
    clips = memory.eligible_clips(video_id, "DAY1", query_time)
    ranked = rank_clip_memories(query, clips, top_k, semantic_client=semantic_client)
    hits = [
        ClipHit(clip=clip, score=score, rank=rank)
        for rank, (clip, score) in enumerate(ranked[:top_k], start=1)
    ]
    bundle = EvidenceBundle(
        strategy="M2_flat_clip_top3",
        video_id=video_id,
        query_date="DAY1",
        query_time=query_time,
        clips=[EvidenceClip.from_hit(hit) for hit in hits],
        day_hits=[],
        hour_hits=[],
        retrieval_latency_ms=round((time.perf_counter() - started) * 1000),
        trace={"retrieval": "flat_30_second_clip", "top_clips": top_k},
    )
    return EvidenceSelection(
        strategy=bundle.strategy,
        interval_timestamps=[(hit.clip.start_time, hit.clip.end_time) for hit in hits],
        evidence_bundle=bundle,
    )


def temporal_valid(selection: EvidenceSelection, query_time: float) -> bool:
    if any(value > query_time + 1e-6 for value in selection.point_timestamps):
        return False
    if selection.evidence_bundle is None:
        return all(end <= query_time + 1e-6 for _, end in selection.interval_timestamps)
    return all(
        is_complete_before(clip.date, clip.end_time, "DAY1", query_time)
        for clip in selection.evidence_bundle.clips
    )


def answer_or_error(
    answerer: QwenACAnswerer | None,
    item: dict[str, Any],
    selection: EvidenceSelection,
    timeline: VideoTimeline,
) -> tuple[AnswerResult | None, str | None]:
    if answerer is None:
        return None, None
    try:
        return answerer.answer(item, selection, timeline), None
    except Exception as error:
        return None, f"{type(error).__name__}: {error}"


def write_figures(rows: list[dict[str, Any]], output_dir: Path) -> None:
    import matplotlib.pyplot as plt
    import numpy as np

    labels = [row["method"] for row in rows]
    x = np.arange(len(labels))
    width = 0.36
    figure, axis = plt.subplots(figsize=(9, 5))
    accuracy = [float(row["answer_accuracy"] or 0) for row in rows]
    recall = [float(row["evidence_recall_at_3"]) for row in rows]
    axis.bar(x - width / 2, accuracy, width, label="Answer accuracy", color="#4C78A8")
    axis.bar(x + width / 2, recall, width, label="Evidence Recall@3", color="#F58518")
    axis.set_xticks(x, labels, rotation=15)
    axis.set_ylim(0, 1)
    axis.set_ylabel("Rate")
    axis.set_title("GroundVQA C4: accuracy and evidence retrieval")
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_dir / "accuracy_retrieval_comparison.png", dpi=180)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(9, 5))
    retrieval = [float(row["avg_retrieval_latency_ms"]) for row in rows]
    answer = [float(row["avg_answer_latency_ms"]) for row in rows]
    axis.bar(labels, retrieval, label="Retrieval", color="#72B7B2")
    axis.bar(labels, answer, bottom=retrieval, label="Answer", color="#E45756")
    axis.set_ylabel("Milliseconds")
    axis.set_title("GroundVQA average end-to-end latency")
    axis.tick_params(axis="x", rotation=15)
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_dir / "latency_comparison.png", dpi=180)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate GroundVQA with M0/M1/EgoRAG without answer/label leakage."
    )
    parser.add_argument("--qa-json", type=Path, required=True)
    parser.add_argument("--memory-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--split")
    parser.add_argument("--m1-frames", type=int, default=64)
    parser.add_argument("--tolerance", type=float, default=0.5)
    parser.add_argument("--skip-answer", action="store_true")
    parser.add_argument("--limit", type=int)
    parser.add_argument(
        "--question-ids",
        help="Optional comma-separated public question IDs for targeted reproducible diagnostics.",
    )
    parser.add_argument("--methods", default="M0,M1,M2_flat,M2")
    parser.add_argument(
        "--retrieval-query",
        choices=("question", "question_choices", "expanded"),
        default="expanded",
    )
    parser.add_argument("--provider", default="siliconflow")
    parser.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct")
    parser.add_argument(
        "--semantic-retrieval",
        action="store_true",
        help="Fuse cached Qwen embeddings with sentence-level BM25 inside EgoRAG.",
    )
    parser.add_argument("--embedding-model", default="Qwen/Qwen3-Embedding-0.6B")
    parser.add_argument("--embedding-dimensions", type=int, default=1024)
    parser.add_argument(
        "--skip-evidence-verifier",
        action="store_true",
        help="Ablation: send retrieved clips directly to the answerer.",
    )
    parser.add_argument(
        "--query-rewriter",
        choices=("none", "qwen"),
        default="none",
        help="Paper-style public-question re-querying; choices and labels are never supplied.",
    )
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    videos = load_groundvqa_split(args.qa_json, split=args.split)
    samples = list(iter_samples(videos))
    if args.question_ids:
        wanted = {item.strip() for item in args.question_ids.split(",") if item.strip()}
        samples = [sample for sample in samples if sample.public.question_id in wanted]
        missing = wanted - {sample.public.question_id for sample in samples}
        if missing:
            raise ValueError(f"unknown question IDs: {sorted(missing)}")
    if args.limit is not None:
        samples = samples[: args.limit]
    timelines = {
        video.video_id: VideoTimeline.from_video(video.video_path) for video in videos
    }
    memory = HierarchicalMemoryBank.from_directory(args.memory_dir)
    semantic_client = (
        SemanticEmbeddingClient(
            args.output_dir / "embedding_cache",
            provider=args.provider,
            model=args.embedding_model,
            dimensions=args.embedding_dimensions,
        )
        if args.semantic_retrieval
        else None
    )
    egorag = HierarchicalEgoRAG(
        memory,
        top_days=1,
        top_hours=1,
        top_clips=3,
        semantic_client=semantic_client,
    )
    answerer = (
        None
        if args.skip_answer
        else QwenACAnswerer(
            args.output_dir / "cache",
            provider=args.provider,
            model=args.model,
            verify_evidence=not args.skip_evidence_verifier,
        )
    )
    rewriter = (
        EgoRAGQueryRewriter(
            args.output_dir / "rewrite_cache",
            provider=args.provider,
            model=args.model,
        )
        if args.query_rewriter == "qwen"
        else None
    )
    methods = [item.strip() for item in args.methods.split(",") if item.strip()]
    predictions = []

    for sample in samples:
        public = sample.public
        item = public.answerer_item()
        timeline = timelines[public.video_id]
        retrieval_query = public.retrieval_query_text(args.retrieval_query)
        rewrite = rewriter.rewrite(public.question) if rewriter is not None else None
        retrieval_queries = [retrieval_query]
        if rewrite is not None and rewrite.search_query not in retrieval_queries:
            retrieval_queries.append(rewrite.search_query)
        for method in methods:
            started = time.perf_counter()
            if method == "M0":
                selection = select_m0(public.query_time)
            elif method == "M1":
                selection = select_m1(timeline, public.query_time, args.m1_frames)
            elif method == "M2_flat":
                selection = flat_clip_selection(
                    memory,
                    retrieval_queries,
                    public.video_id,
                    public.query_time,
                    semantic_client=semantic_client,
                )
            elif method == "M2":
                selection = select_m2_egorag(
                    egorag,
                    retrieval_queries,
                    public.query_time,
                    public.video_id,
                    query_date="DAY1",
                )
            elif method == "M2+":
                selection = select_m2_egorag(
                    egorag,
                    retrieval_queries,
                    public.query_time,
                    public.video_id,
                    query_date="DAY1",
                    event_aware=True,
                )
            else:
                raise ValueError(f"unknown method: {method}")
            measured_ms = round((time.perf_counter() - started) * 1000)
            retrieval_ms = (
                selection.evidence_bundle.retrieval_latency_ms
                if selection.evidence_bundle is not None
                else measured_ms
            )
            answer, error = answer_or_error(answerer, item, selection, timeline)
            predicted = answer.answer if answer is not None else "UNKNOWN"

            # Ground truth is accessed only after retrieval and answering finish.
            truth = sample.ground_truth
            hit = evidence_window_hit(selection, truth.temporal_windows, args.tolerance)
            row = {
                "method": method,
                "question_id": public.question_id,
                "video_id": public.video_id,
                "video_path": public.video_path.name,
                "query_time": public.query_time,
                "question": public.question,
                "retrieval_query_mode": args.retrieval_query,
                "query_rewriter": args.query_rewriter,
                "retrieval_query": retrieval_queries,
                "rewrite_latency_ms": rewrite.latency_ms if rewrite is not None else 0,
                "rewrite_input_tokens": rewrite.input_tokens if rewrite is not None else 0,
                "rewrite_output_tokens": rewrite.output_tokens if rewrite is not None else 0,
                "rewrite_cache_hit": rewrite.cache_hit if rewrite is not None else False,
                "rewrite_error": rewrite.error if rewrite is not None else None,
                "gold": truth.answer_letter,
                "gold_text": truth.answer_text,
                "predicted": predicted,
                "correct": (predicted == truth.answer_letter) if answerer is not None else None,
                "target_hit": hit,
                "target_windows": [list(window) for window in truth.temporal_windows],
                "temporal_valid": temporal_valid(selection, public.query_time),
                "evidence_count": len(selection.point_timestamps)
                + len(selection.interval_timestamps),
                "retrieval_latency_ms": retrieval_ms,
                "answer_latency_ms": answer.latency_ms if answer is not None else 0,
                "input_tokens": answer.input_tokens if answer is not None else 0,
                "output_tokens": answer.output_tokens if answer is not None else 0,
                "cache_hit": answer.cache_hit if answer is not None else False,
                "answer_error": error,
                "evidence_ids": (
                    [clip.clip_id for clip in selection.evidence_bundle.clips]
                    if selection.evidence_bundle is not None
                    else []
                ),
                "retrieval_trace": (
                    selection.evidence_bundle.trace
                    if selection.evidence_bundle is not None
                    else {"strategy": selection.strategy}
                ),
                "answer_reason": answer.reason if answer is not None else "",
            }
            predictions.append(row)
            print(
                f"{method} {public.question_id} pred={predicted} "
                f"hit={hit} valid={row['temporal_valid']} error={bool(error)}",
                flush=True,
            )

    with (args.output_dir / "predictions.jsonl").open("w", encoding="utf-8") as handle:
        for row in predictions:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    memory_files = [
        args.memory_dir / "clip_memory.jsonl",
        args.memory_dir / "hour_summaries.jsonl",
        args.memory_dir / "day_summaries.jsonl",
    ]
    memory_bytes = sum(path.stat().st_size for path in memory_files)
    summaries = []
    for method in methods:
        rows = [row for row in predictions if row["method"] == method]
        answered = [row for row in rows if row["correct"] is not None]
        summaries.append(
            {
                "method": method,
                "questions": len(rows),
                "answer_accuracy": (
                    sum(bool(row["correct"]) for row in answered) / len(answered)
                    if answered
                    else None
                ),
                "answer_success_rate": (
                    sum(not bool(row["answer_error"]) for row in rows) / len(rows)
                    if answerer is not None
                    else None
                ),
                "accuracy_on_success": (
                    sum(bool(row["correct"]) for row in rows if not row["answer_error"])
                    / sum(not bool(row["answer_error"]) for row in rows)
                    if answerer is not None
                    and any(not row["answer_error"] for row in rows)
                    else None
                ),
                "evidence_recall_at_3": sum(bool(row["target_hit"]) for row in rows)
                / len(rows),
                "temporal_validity": sum(bool(row["temporal_valid"]) for row in rows)
                / len(rows),
                "avg_retrieval_latency_ms": sum(row["retrieval_latency_ms"] for row in rows)
                / len(rows),
                "avg_rewrite_latency_ms": sum(row["rewrite_latency_ms"] for row in rows)
                / len(rows),
                "avg_answer_latency_ms": sum(row["answer_latency_ms"] for row in rows)
                / len(rows),
                "avg_end_to_end_latency_ms": sum(
                    row["rewrite_latency_ms"]
                    + row["retrieval_latency_ms"]
                    + row["answer_latency_ms"]
                    for row in rows
                )
                / len(rows),
                "avg_query_tokens": sum(
                    (row["input_tokens"] or 0)
                    + (row["output_tokens"] or 0)
                    + (row["rewrite_input_tokens"] or 0)
                    + (row["rewrite_output_tokens"] or 0)
                    for row in rows
                )
                / len(rows),
                "answer_errors": sum(bool(row["answer_error"]) for row in rows),
                "memory_storage_bytes": memory_bytes if method.startswith("M2") else 0,
            }
        )
    with (args.output_dir / "metrics.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)

    caption_path = args.memory_dir / "caption_metrics.json"
    caption = json.loads(caption_path.read_text(encoding="utf-8")) if caption_path.exists() else {}
    summary_path = args.memory_dir / "summary_metrics.json"
    summary_metrics = (
        json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    )
    ingestion_input = int(caption.get("input_tokens", 0)) + int(
        summary_metrics.get("input_tokens", 0)
    )
    ingestion_output = int(caption.get("output_tokens", 0)) + int(
        summary_metrics.get("output_tokens", 0)
    )
    seconds_by_video: dict[str, float] = {}
    for clip in memory.clips:
        seconds_by_video[clip.video_id] = max(
            seconds_by_video.get(clip.video_id, 0.0), clip.end_time
        )
    video_hours = sum(seconds_by_video.values()) / 3600
    cost = {
        "memory_construction": {
            "input_tokens": ingestion_input,
            "output_tokens": ingestion_output,
            "caption_input_tokens": int(caption.get("input_tokens", 0)),
            "caption_output_tokens": int(caption.get("output_tokens", 0)),
            "summary_input_tokens": int(summary_metrics.get("input_tokens", 0)),
            "summary_output_tokens": int(summary_metrics.get("output_tokens", 0)),
            "clips_ok": caption.get("clips_ok"),
            "effective_captioned_clips": caption.get("effective_captioned_clips", caption.get("clips_ok")),
            "video_hours": video_hours,
            "tokens_per_video_hour": (
                (ingestion_input + ingestion_output) / video_hours if video_hours else None
            ),
        },
        "memory_storage_bytes": memory_bytes,
        "semantic_retrieval": {
            "enabled": semantic_client is not None,
            "model": args.embedding_model if semantic_client is not None else None,
            "api_calls": semantic_client.api_calls if semantic_client is not None else 0,
            "input_tokens": semantic_client.input_tokens if semantic_client is not None else 0,
        },
        "query_time": {
            summary["method"]: {
                "tokens_per_query": summary["avg_query_tokens"],
                "total_tokens": sum(
                    (row["input_tokens"] or 0)
                    + (row["output_tokens"] or 0)
                    + (row["rewrite_input_tokens"] or 0)
                    + (row["rewrite_output_tokens"] or 0)
                    for row in predictions
                    if row["method"] == summary["method"]
                ),
            }
            for summary in summaries
        },
    }
    (args.output_dir / "cost_metrics.json").write_text(
        json.dumps(cost, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    write_figures(summaries, args.output_dir)
    print(json.dumps({"metrics": summaries, "cost": cost}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
