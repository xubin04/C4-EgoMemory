from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path


def category(row: dict) -> str:
    hit = bool(row.get("target_hit"))
    correct = bool(row.get("correct"))
    if hit and correct:
        return "retrieved_and_correct"
    if hit:
        return "retrieved_but_wrong"
    if correct:
        return "missed_but_correct"
    return "missed_and_wrong"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Split GroundVQA errors into retrieval and answer-generation quadrants."
    )
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--method", default="M2")
    args = parser.parse_args()

    rows = [
        json.loads(line)
        for line in args.predictions.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    rows = [row for row in rows if row.get("method") == args.method]
    if not rows:
        raise ValueError(f"no predictions for method {args.method!r}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_rows = []
    for row in rows:
        output_rows.append(
            {
                "method": row.get("method"),
                "question_id": row.get("question_id"),
                "question": row.get("question"),
                "gold": row.get("gold"),
                "gold_text": row.get("gold_text"),
                "predicted": row.get("predicted"),
                "correct": row.get("correct"),
                "target_hit": row.get("target_hit"),
                "diagnostic_category": category(row),
                "target_windows": json.dumps(row.get("target_windows", [])),
                "evidence_ids": ";".join(row.get("evidence_ids", [])),
                "answer_reason": row.get("answer_reason", ""),
            }
        )

    csv_path = args.output_dir / "error_quadrants.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(output_rows[0]))
        writer.writeheader()
        writer.writerows(output_rows)

    counts = Counter(row["diagnostic_category"] for row in output_rows)
    summary = {
        "method": args.method,
        "questions": len(output_rows),
        "counts": dict(sorted(counts.items())),
        "retrieval_recall": sum(bool(row["target_hit"]) for row in output_rows)
        / len(output_rows),
        "answer_accuracy": sum(bool(row["correct"]) for row in output_rows)
        / len(output_rows),
    }
    (args.output_dir / "error_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    import matplotlib.pyplot as plt

    order = [
        "retrieved_and_correct",
        "retrieved_but_wrong",
        "missed_but_correct",
        "missed_and_wrong",
    ]
    labels = [
        "Hit + correct",
        "Hit + wrong",
        "Miss + correct",
        "Miss + wrong",
    ]
    values = [counts.get(key, 0) for key in order]
    colors = ["#54A24B", "#F58518", "#4C78A8", "#E45756"]
    figure, axis = plt.subplots(figsize=(8.5, 4.8))
    bars = axis.bar(labels, values, color=colors)
    axis.bar_label(bars, labels=[str(value) for value in values], padding=3)
    axis.set_ylim(0, max(values) + 2)
    axis.set_ylabel("Questions")
    axis.set_title(f"{args.method} retrieval/answer error quadrants")
    figure.tight_layout()
    figure.savefig(args.output_dir / "error_quadrants.png", dpi=180)
    plt.close(figure)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
