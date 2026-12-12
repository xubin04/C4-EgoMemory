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
    print(output)


if __name__ == "__main__":
    main()
