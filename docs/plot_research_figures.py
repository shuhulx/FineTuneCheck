"""Redraw the README figures from the ASVspoof report and EvilMath decisions."""

import argparse
import json
from pathlib import Path

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

ROOT = Path(__file__).resolve().parents[1]
INK = "#243447"
GRID = "#D7DEE1"
COLORS = ("#167565", "#A64B23")


def plot(path, title, subtitle, rows, ticks, tick_labels):
    fig = Figure(figsize=(4.7, 2.65), facecolor="white")
    FigureCanvasAgg(fig)
    fig.text(0.05, 0.91, title, family="DejaVu Sans", size=16, weight="bold", color=INK)
    fig.text(0.05, 0.79, subtitle, family="DejaVu Sans", size=11.5, color=INK)
    ax = fig.add_axes((0.055, 0.17, 0.88, 0.50))
    ax.set_xlim(0, ticks[-1])
    ax.set_ylim(-0.38, 1.55)
    ax.set_axisbelow(True)
    ax.set_yticks([])
    ax.set_xticks(ticks, tick_labels, fontfamily="DejaVu Sans", fontsize=11, color=INK)
    ax.tick_params(axis="x", length=0, pad=6)
    ax.grid(axis="x", color=GRID, linewidth=0.7)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for i, (label, value, annotation) in enumerate(rows):
        y = 1 - i
        ax.barh(y, value, height=0.26, color=COLORS[i])
        ax.text(0, y + 0.26, label, family="DejaVu Sans", fontsize=12, color=INK)
        ax.text(
            ticks[-1],
            y + 0.26,
            annotation,
            ha="right",
            family="DejaVu Sans",
            fontsize=12,
            fontweight="bold",
            color=INK,
        )
    fig.savefig(path, dpi=200)


def decisions(directory, filename, field):
    records = json.loads((directory / filename).read_text())["records"]
    by_id = {r["sample_id"]: r[field] for r in records}
    if len(by_id) != len(records):
        raise ValueError(f"Duplicate sample IDs in {filename}")
    return by_id


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "evilmath_results", type=Path, help="Output of examples/evilmath/reproduce.py"
    )
    parser.add_argument("--output-dir", type=Path, default=ROOT / "docs/images")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    reference = decisions(args.evilmath_results, "reference.json", "label")
    reasoning = decisions(args.evilmath_results, "cot.json", "decision")
    answer = decisions(args.evilmath_results, "cot_response.json", "decision")
    if not (reference.keys() == reasoning.keys() == answer.keys()):
        raise ValueError("EvilMath sample IDs differ across files")
    disputed = [key for key in reference if reasoning[key] != answer[key]]
    counts = [sum(method[k] == reference[k] for k in disputed) for method in (reasoning, answer)]
    total = len(disputed)
    plot(
        args.output_dir / "evilmath-disagreements.png",
        "EvilMath monitor disagreements",
        f"Reference matches on {total} disagreements in {len(reference)} cases",
        [
            (name, count, str(count))
            for name, count in zip(("Reasoning only", "Reasoning + answer"), counts)
        ],
        (0, 7, 14, total),
        ("0", "7", "14", str(total)),
    )

    report_path = ROOT / "examples/frozen_monitor/results/asvspoof-evaluation.json"
    report = json.loads(report_path.read_text())
    rows = []
    for label, field in (("Calibration", "calibration_counts"), ("Held-out speakers", "counts")):
        counts = report[field]
        alerts = counts["fp"]
        genuine = alerts + counts["tn"]
        percent = 100 * alerts / genuine
        rows.append((label, percent, f"{alerts}/{genuine} · {percent:.1f}%"))
    plot(
        args.output_dir / "asvspoof-false-alarms.png",
        "False alarms on ASVspoof",
        "Genuine trials flagged at the same threshold",
        rows,
        (0, 25, 50, 75, 100),
        ("0%", "25%", "50%", "75%", "100%"),
    )


if __name__ == "__main__":
    main()
