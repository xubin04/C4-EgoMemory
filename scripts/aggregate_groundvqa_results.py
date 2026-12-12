from __future__ import annotations

import argparse
import csv
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Combine GroundVQA evaluation CSV files.")
    parser.add_argument(
        "--experiment",
        action="append",
        required=True,
        metavar="LABEL=METRICS_CSV",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for value in args.experiment:
        label, separator, raw_path = value.partition("=")
        if not separator:
            raise ValueError(f"experiment must be LABEL=PATH: {value}")
        with Path(raw_path).open(encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                rows.append({"experiment": label, **row})
    output = args.output_dir / "experiment_summary.csv"
    with output.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    import matplotlib.pyplot as plt

    labels = [f"{row['experiment']}\n{row['method']}" for row in rows]
    recall = [float(row["evidence_recall_at_3"]) for row in rows]
    colors = ["#4C78A8" if row["experiment"] == "8 frames" else "#F58518" for row in rows]
    figure, axis = plt.subplots(figsize=(11, 5.5))
    bars = axis.bar(labels, recall, color=colors)
    axis.bar_label(bars, labels=[f"{value:.0%}" for value in recall], padding=3)
    axis.set_ylim(0, 0.75)
    axis.set_ylabel("Evidence hit rate")
    axis.set_title("GroundVQA development retrieval ablation (20 questions)")
    axis.tick_params(axis="x", rotation=20)
    figure.tight_layout()
    figure.savefig(args.output_dir / "retrieval_ablation.png", dpi=180)
    plt.close(figure)

    if all(row.get("answer_accuracy") not in (None, "") for row in rows):
        accuracy = [float(row["answer_accuracy"]) for row in rows]
        x = list(range(len(rows)))
        width = 0.36
        figure, axis = plt.subplots(figsize=(11, 5.5))
        accuracy_bars = axis.bar(
            [value - width / 2 for value in x],
            accuracy,
            width,
            label="Answer accuracy",
            color="#4C78A8",
        )
        recall_bars = axis.bar(
            [value + width / 2 for value in x],
            recall,
            width,
            label="Evidence hit / Recall@3",
            color="#F58518",
        )
        axis.bar_label(accuracy_bars, labels=[f"{value:.0%}" for value in accuracy], padding=3)
        axis.bar_label(recall_bars, labels=[f"{value:.0%}" for value in recall], padding=3)
        axis.set_xticks(x, labels, rotation=20)
        axis.set_ylim(0, 0.75)
        axis.set_ylabel("Rate")
        axis.set_title("GroundVQA SiliconFlow development results (20 questions)")
        axis.legend()
        figure.tight_layout()
        figure.savefig(args.output_dir / "accuracy_retrieval_summary.png", dpi=180)
        plt.close(figure)

        latency = [float(row["avg_end_to_end_latency_ms"]) / 1000 for row in rows]
        figure, axis = plt.subplots(figsize=(10, 5.2))
        bars = axis.bar(labels, latency, color="#54A24B")
        axis.bar_label(bars, labels=[f"{value:.2f}s" for value in latency], padding=3)
        axis.set_ylabel("Seconds per question")
        axis.set_title("GroundVQA end-to-end latency")
        axis.tick_params(axis="x", rotation=15)
        figure.tight_layout()
        figure.savefig(args.output_dir / "latency_summary.png", dpi=180)
        plt.close(figure)

        query_tokens = [float(row["avg_query_tokens"]) for row in rows]
        figure, axis = plt.subplots(figsize=(10, 5.2))
        bars = axis.bar(labels, query_tokens, color="#B279A2")
        axis.bar_label(bars, labels=[f"{value:,.0f}" for value in query_tokens], padding=3)
        axis.set_ylabel("Tokens per question")
        axis.set_title("GroundVQA query-time token cost")
        axis.tick_params(axis="x", rotation=15)
        figure.tight_layout()
        figure.savefig(args.output_dir / "query_token_summary.png", dpi=180)
        plt.close(figure)
    print(output)


if __name__ == "__main__":
    main()
