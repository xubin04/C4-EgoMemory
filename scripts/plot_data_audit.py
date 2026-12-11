"""Plot the measured coverage gaps in the current EgoMemory dataset."""

from pathlib import Path

import matplotlib.pyplot as plt


def main() -> None:
    labels = [
        "30 s clip captions",
        "Clips with structured memory",
        "Clips with state changes",
        "Six-second windows processed",
    ]
    values = [100.0, 33 / 137 * 100, 9 / 137 * 100, 46 / 683 * 100]
    details = ["137/137", "33/137", "9/137", "46/683"]
    colors = ["#2E8B57", "#E0A12B", "#D76745", "#B34747"]

    fig, ax = plt.subplots(figsize=(10, 4.8))
    bars = ax.barh(labels, values, color=colors, height=0.58)
    ax.invert_yaxis()
    ax.set_xlim(0, 108)
    ax.set_xlabel("Coverage (%)")
    ax.set_title("EgoMemory data readiness: captions are complete, event data is not")
    ax.grid(axis="x", alpha=0.2)

    for bar, value, detail in zip(bars, values, details):
        ax.text(
            value + 1.2,
            bar.get_y() + bar.get_height() / 2,
            f"{value:.1f}%  ({detail})",
            va="center",
            fontsize=10,
        )

    fig.tight_layout()
    output = Path("results/data_audit/data_readiness_overview.png")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(output)


if __name__ == "__main__":
    main()
