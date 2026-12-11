from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
import time
from typing import Any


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
from egomemory.retrieval import BM25Retriever
from egomemory.srt_memory import Observation
from egomemory.strategies import (
    EvidenceSelection,
    select_m0,
    select_m1,
    select_m2_egorag,
)
from egomemory.time_utils import parse_clock
from egomemory.video_reader import VideoTimeline


ALLOWED_QUERY_FIELDS = {
    "ID",
    "query_time",
    "trigger",
    "trigger_chinese",
    "question",
    "question_chinese",
    "choice_a",
    "choice_a_chinese",
    "choice_b",
    "choice_b_chinese",
    "choice_c",
    "choice_c_chinese",
    "choice_d",
    "choice_d_chinese",
}


def public_query(item: dict[str, Any]) -> dict[str, Any]:
    """Hard boundary: retrieval/answer code never receives gold or target labels."""
    return {key: item[key] for key in ALLOWED_QUERY_FIELDS if key in item}


def query_text(item: dict[str, Any]) -> str:
    # Choices are public query context in the course benchmark. They are included
    # symmetrically for every method; gold answers and hidden keyword labels are not.
    return " ".join(
        [
            item["question"],
            item.get("question_chinese", ""),
            item.get("trigger", ""),
            item.get("trigger_chinese", ""),
            *[
                f"{item[f'choice_{letter}']} {item.get(f'choice_{letter}_chinese', '')}"
                for letter in "abcd"
            ],
        ]
    )


def flat_clip_selection(
    memory: HierarchicalMemoryBank,
    query: str,
    video_id: str,
    query_date: str,
    query_time: float,
    top_k: int = 3,
) -> EvidenceSelection:
    started = time.perf_counter()
    clips = memory.eligible_clips(video_id, query_date, query_time)
    ranked = rank_clip_memories(query, clips, top_k)
    clip_hits = [
        ClipHit(clip=clip, score=score, rank=rank)
        for rank, (clip, score) in enumerate(ranked[:top_k], start=1)
    ]
    latency_ms = round((time.perf_counter() - started) * 1000)
    bundle = EvidenceBundle(
        strategy="M2_flat_clip_top3",
        video_id=video_id,
        query_date=query_date,
        query_time=query_time,
        clips=[EvidenceClip.from_hit(hit) for hit in clip_hits],
        day_hits=[],
        hour_hits=[],
        retrieval_latency_ms=latency_ms,
        trace={"retrieval": "flat_30_second_clip", "top_clips": top_k},
    )
    return EvidenceSelection(
        strategy=bundle.strategy,
        interval_timestamps=[(clip.start_time, clip.end_time) for clip, _ in ranked[:top_k]],
        evidence_bundle=bundle,
    )


def target_hit(selection: EvidenceSelection, target: float, tolerance: float) -> bool:
    if any(abs(value - target) <= tolerance for value in selection.point_timestamps):
        return True
    return any(
        start - tolerance <= target <= end + tolerance
        for start, end in selection.interval_timestamps
    )


def temporal_valid(
    selection: EvidenceSelection, query_date: str, query_time: float
) -> bool:
    if any(value > query_time + 1e-6 for value in selection.point_timestamps):
        return False
    if selection.evidence_bundle is None:
        return all(end <= query_time + 1e-6 for _, end in selection.interval_timestamps)
    return all(
        is_complete_before(clip.date, clip.end_time, query_date, query_time)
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


def write_figures(summaries: list[dict[str, Any]], output_dir: Path) -> None:
    import matplotlib.pyplot as plt
    import numpy as np

    labels = [row["method"] for row in summaries]
    x = np.arange(len(labels))
    width = 0.36
    figure, axis = plt.subplots(figsize=(10, 5.2))
    accuracy = [float(row["answer_accuracy"]) for row in summaries]
    recall = [float(row["evidence_recall"]) for row in summaries]
    axis.bar(x - width / 2, accuracy, width, label="Answer accuracy", color="#4C78A8")
    axis.bar(x + width / 2, recall, width, label="Evidence recall", color="#F58518")
    axis.set_xticks(x, labels, rotation=15)
    axis.set_ylim(0, 1)
    axis.set_ylabel("Rate")
    axis.set_title("EgoMemory A+C: accuracy and evidence retrieval")
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_dir / "accuracy_retrieval_comparison.png", dpi=180)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(10, 5.2))
    retrieval = [float(row["avg_retrieval_latency_ms"]) for row in summaries]
    answer = [float(row["avg_answer_latency_ms"]) for row in summaries]
    axis.bar(labels, retrieval, label="Retrieval", color="#72B7B2")
    axis.bar(labels, answer, bottom=retrieval, label="Answer", color="#E45756")
    axis.set_ylabel("Milliseconds")
    axis.set_title("Average end-to-end latency")
    axis.tick_params(axis="x", rotation=15)
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_dir / "latency_comparison.png", dpi=180)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(10, 5.2))
    tokens = [float(row["avg_query_tokens"]) for row in summaries]
    axis.bar(labels, tokens, color="#54A24B")
    axis.set_ylabel("Tokens per query")
    axis.set_title("Query-time token cost")
    axis.tick_params(axis="x", rotation=15)
    figure.tight_layout()
    figure.savefig(output_dir / "query_token_comparison.png", dpi=180)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate M0/M1/EgoRAG/M2+ without label leakage.")
    parser.add_argument("--data-root", type=Path, default=ROOT / "vedio_test_20")
    parser.add_argument("--memory-dir", type=Path, default=ROOT / "results/egorag/memory")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/egorag/evaluation")
    parser.add_argument("--video-id", default="A1_JAKE_DAY1")
    parser.add_argument("--m1-frames", type=int, default=64)
    parser.add_argument("--tolerance", type=float, default=5.0)
    parser.add_argument("--skip-answer", action="store_true")
    parser.add_argument(
        "--methods",
        default="M0,M1,M2_flat,M2,M2+",
        help="Comma-separated subset of M0,M1,M2_flat,M2,M2+",
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    methods = [value.strip() for value in args.methods.split(",") if value.strip()]
    timeline = VideoTimeline(args.data_root / "A1_JAKE/DAY1")
    memory = HierarchicalMemoryBank.from_directory(args.memory_dir)
    egorag = HierarchicalEgoRAG(memory, top_days=1, top_hours=2, top_clips=3)
    questions = json.loads((args.data_root / "EgoLifeQA.json").read_text(encoding="utf-8"))
    answerer = None if args.skip_answer else QwenACAnswerer(args.output_dir / "cache")
    predictions = []

    for raw_item in questions:
        item = public_query(raw_item)
        query_date = item["query_time"]["date"]
        query_time = parse_clock(item["query_time"]["time"])
        query = query_text(item)
        for method in methods:
            started = time.perf_counter()
            if method == "M0":
                selection = select_m0(query_time)
            elif method == "M1":
                selection = select_m1(timeline, query_time, args.m1_frames)
            elif method == "M2_flat":
                selection = flat_clip_selection(
                    memory, query, args.video_id, query_date, query_time
                )
            elif method == "M2":
                selection = select_m2_egorag(
                    egorag, query, query_time, args.video_id, query_date=query_date
                )
            elif method == "M2+":
                selection = select_m2_egorag(
                    egorag,
                    query,
                    query_time,
                    args.video_id,
                    query_date=query_date,
                    event_aware=True,
                )
            else:
                raise ValueError(f"Unknown method: {method}")
            measured_retrieval_ms = round((time.perf_counter() - started) * 1000)
            retrieval_ms = (
                selection.evidence_bundle.retrieval_latency_ms
                if selection.evidence_bundle is not None
                else measured_retrieval_ms
            )
            answer, error = answer_or_error(answerer, item, selection, timeline)
            predicted = answer.answer if answer is not None else "UNKNOWN"
            # Gold fields are read only after retrieval and answering have completed.
            target = parse_clock(raw_item["target_time"]["time"])
            row = {
                "method": method,
                "question_id": item["ID"],
                "query_date": query_date,
                "query_time": query_time,
                "gold": raw_item["answer"],
                "predicted": predicted,
                "correct": predicted == raw_item["answer"],
                "target_hit": target_hit(selection, target, args.tolerance),
                "temporal_valid": temporal_valid(selection, query_date, query_time),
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
                f"{method} q{item['ID']} pred={predicted} gold={raw_item['answer']} "
                f"hit={row['target_hit']} valid={row['temporal_valid']} "
                f"error={bool(error)}",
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
        summaries.append(
            {
                "method": method,
                "questions": len(rows),
                "answer_accuracy": sum(bool(row["correct"]) for row in rows) / len(rows),
                "evidence_recall": sum(bool(row["target_hit"]) for row in rows) / len(rows),
                "temporal_validity": sum(bool(row["temporal_valid"]) for row in rows) / len(rows),
                "avg_retrieval_latency_ms": sum(row["retrieval_latency_ms"] for row in rows) / len(rows),
                "avg_answer_latency_ms": sum(row["answer_latency_ms"] for row in rows) / len(rows),
                "avg_end_to_end_latency_ms": sum(
                    row["retrieval_latency_ms"] + row["answer_latency_ms"] for row in rows
                )
                / len(rows),
                "avg_query_tokens": sum(
                    (row["input_tokens"] or 0) + (row["output_tokens"] or 0) for row in rows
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

    build_metrics_path = ROOT / "results/memory_pilot/build_metrics.json"
    build_metrics = (
        json.loads(build_metrics_path.read_text(encoding="utf-8"))
        if build_metrics_path.exists()
        else {}
    )
    caption_metrics_path = args.memory_dir / "caption_metrics.json"
    summary_metrics_path = args.memory_dir / "summary_metrics.json"
    caption_metrics = (
        json.loads(caption_metrics_path.read_text(encoding="utf-8"))
        if caption_metrics_path.exists()
        else {}
    )
    summary_metrics = (
        json.loads(summary_metrics_path.read_text(encoding="utf-8"))
        if summary_metrics_path.exists()
        else {}
    )
    ingestion_input = int(caption_metrics.get("input_tokens", 0)) + int(
        summary_metrics.get("input_tokens", 0)
    )
    ingestion_output = int(caption_metrics.get("output_tokens", 0)) + int(
        summary_metrics.get("output_tokens", 0)
    )
    ingestion_tokens = ingestion_input + ingestion_output
    video_hours = sum(clip.duration for clip in timeline.clips) / 3600.0
    pilot_tokens = int(build_metrics.get("input_tokens", 0)) + int(
        build_metrics.get("output_tokens", 0)
    )
    pilot_hours = float(build_metrics.get("windows_ok", 0)) * 6.0 / 3600.0
    cost = {
        "memory_construction": {
            "source": [str(caption_metrics_path), str(summary_metrics_path)],
            "scope": "137 native 30-second Qwen captions plus Qwen map-reduce hour/day summaries",
            "input_tokens": ingestion_input,
            "output_tokens": ingestion_output,
            "total_tokens": ingestion_tokens,
            "processed_video_hours": video_hours,
            "tokens_per_processed_video_hour": (
                ingestion_tokens / video_hours if video_hours else None
            ),
        },
        "memory_storage": {
            "storage_bytes": memory_bytes,
            "clip_captions": caption_metrics.get("clips_ok"),
            "hour_summaries": summary_metrics.get("hour_summaries"),
            "day_summaries": summary_metrics.get("day_summaries"),
        },
        "existing_b_pilot_separate": {
            "source": str(build_metrics_path),
            "total_tokens": pilot_tokens,
            "processed_video_hours": pilot_hours,
            "tokens_per_processed_video_hour": (
                pilot_tokens / pilot_hours if pilot_hours else None
            ),
        },
        "query_time": {
            row["method"]: {
                "total_tokens": sum(
                    (item["input_tokens"] or 0) + (item["output_tokens"] or 0)
                    for item in predictions
                    if item["method"] == row["method"]
                ),
                "tokens_per_query": row["avg_query_tokens"],
            }
            for row in summaries
        },
    }
    (args.output_dir / "cost_metrics.json").write_text(
        json.dumps(cost, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    write_figures(summaries, args.output_dir)
    print(json.dumps({"metrics": summaries, "cost": cost}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

