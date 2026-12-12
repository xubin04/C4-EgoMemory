from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import re
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from egomemory.qaego4d import iter_samples, load_groundvqa_split
from egomemory.clip_index import build_clip_manifest
from egomemory.video_reader import VideoTimeline


VAGUE_REFERENCE = re.compile(r"\b(the object|the item|it|this|that|something)\b", re.I)


def _raw_query_time_flags(path: Path) -> list[bool]:
    records = json.loads(path.read_text(encoding="utf-8"))
    return [
        "query_time_sec" in question
        for record in records
        for question in record.get("conversations", [])
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit GroundVQA data without model inference.")
    parser.add_argument("--dev-json", type=Path, required=True)
    parser.add_argument("--test-json", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    split_summaries = {}
    for split, path in (("dev", args.dev_json), ("test", args.test_json)):
        videos = load_groundvqa_split(path, split=split)
        flags = iter(_raw_query_time_flags(path))
        duration_mismatches = 0
        for video in videos:
            probed = VideoTimeline.from_video(video.video_path).end
            duration_mismatches += abs(probed - video.duration) > 0.2
            samples = list(video.samples)
            for sample in samples:
                public, truth = sample.public, sample.ground_truth
                total_window = sum(end - start for start, end in truth.temporal_windows)
                earliest = min(start for start, _ in truth.temporal_windows)
                latest = max(end for _, end in truth.temporal_windows)
                crossing = any(int(start // 30) != int((end - 1e-9) // 30) for start, end in truth.temporal_windows)
                rows.append(
                    {
                        "split": split,
                        "question_id": public.question_id,
                        "video_id": public.video_id,
                        "video_seconds": public.duration,
                        "question": public.question,
                        "answer_letter": truth.answer_letter,
                        "window_count": len(truth.temporal_windows),
                        "evidence_seconds": round(total_window, 3),
                        "earliest_evidence": earliest,
                        "latest_evidence": latest,
                        "evidence_position": round(earliest / public.duration, 4),
                        "short_le_2s": total_window <= 2,
                        "short_le_5s": total_window <= 5,
                        "short_le_10s": total_window <= 10,
                        "crosses_30s_boundary": crossing,
                        "explicit_query_time": next(flags),
                        "vague_reference": bool(VAGUE_REFERENCE.search(public.question)),
                    }
                )
        split_rows = [row for row in rows if row["split"] == split]
        split_summaries[split] = {
            "videos": len(videos),
            "questions": len(split_rows),
            "video_hours": round(sum(video.duration for video in videos) / 3600, 4),
            "native_30s_clips": sum(
                len(
                    build_clip_manifest(
                        VideoTimeline.from_video(video.video_path), video.video_id, "DAY1"
                    )
                )
                for video in videos
            ),
            "questions_per_video_mean": round(len(split_rows) / len(videos), 3),
            "questions_per_video_min": min(len(video.samples) for video in videos),
            "questions_per_video_max": max(len(video.samples) for video in videos),
            "evidence_seconds_mean": round(
                sum(float(row["evidence_seconds"]) for row in split_rows) / len(split_rows), 3
            ),
            "evidence_seconds_min": min(float(row["evidence_seconds"]) for row in split_rows),
            "evidence_seconds_max": max(float(row["evidence_seconds"]) for row in split_rows),
            "short_le_2s": sum(bool(row["short_le_2s"]) for row in split_rows),
            "short_le_5s": sum(bool(row["short_le_5s"]) for row in split_rows),
            "short_le_10s": sum(bool(row["short_le_10s"]) for row in split_rows),
            "crosses_30s_boundary": sum(bool(row["crosses_30s_boundary"]) for row in split_rows),
            "explicit_query_time": sum(bool(row["explicit_query_time"]) for row in split_rows),
            "vague_reference": sum(bool(row["vague_reference"]) for row in split_rows),
            "answer_distribution": dict(Counter(str(row["answer_letter"]) for row in split_rows)),
            "duration_mismatches_over_0_2s": duration_mismatches,
        }

    normalized_questions = Counter(str(row["question"]).strip().casefold() for row in rows)
    duplicates = {text: count for text, count in normalized_questions.items() if count > 1}
    report = {
        "authoritative_files": {"dev": args.dev_json.name, "test": args.test_json.name},
        "splits": split_summaries,
        "total": {
            "videos": sum(value["videos"] for value in split_summaries.values()),
            "questions": len(rows),
            "video_hours": round(sum(value["video_hours"] for value in split_summaries.values()), 4),
            "native_30s_clips": sum(value["native_30s_clips"] for value in split_summaries.values()),
            "exact_duplicate_question_texts": duplicates,
        },
        "interpretation": {
            "query_time_fallback": "video end when query_time_sec is absent",
            "evidence_metric": "interval overlap with any accepted temporal window",
            "warning": "temporal_windows and answers are evaluation labels, never retrieval inputs",
        },
    }
    (args.output_dir / "dataset_audit.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    with (args.output_dir / "question_audit.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    names = ["dev", "test"]
    axes[0].bar(names, [split_summaries[name]["questions"] for name in names], color=["#4C78A8", "#F58518"])
    axes[0].set_title("Questions by split")
    axes[0].set_ylabel("Count")
    bins = [0, 2, 5, 10, 20, 40, 80, 160]
    for name, color in zip(names, ["#4C78A8", "#F58518"]):
        values = [float(row["evidence_seconds"]) for row in rows if row["split"] == name]
        axes[1].hist(values, bins=bins, alpha=0.65, label=name, color=color)
    axes[1].set_title("Evidence-window duration")
    axes[1].set_xlabel("Seconds")
    axes[1].legend()
    answer_counts = {
        name: Counter(str(row["answer_letter"]) for row in rows if row["split"] == name)
        for name in names
    }
    x = list(range(4))
    axes[2].bar([value - 0.18 for value in x], [answer_counts["dev"][letter] for letter in "ABCD"], 0.36, label="dev")
    axes[2].bar([value + 0.18 for value in x], [answer_counts["test"][letter] for letter in "ABCD"], 0.36, label="test")
    axes[2].set_xticks(x, list("ABCD"))
    axes[2].set_title("Correct-option distribution")
    axes[2].legend()
    figure.tight_layout()
    figure.savefig(args.output_dir / "dataset_quality_overview.png", dpi=180)
    plt.close(figure)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
