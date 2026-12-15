#!/usr/bin/env python3
"""Create a transparent held-out throughput calibration plot for CAP results."""
import csv
import json
import shutil
from pathlib import Path
import statistics

import matplotlib.pyplot as plt


ROOT = Path("results/validation/cap-validation")
DATA = ROOT / "cap_validation_points.csv"


def mape(rows, field):
    return statistics.mean(
        abs(float(row[field]) - float(row["measured_throughput_rounds_s"]))
        / float(row["measured_throughput_rounds_s"]) * 100
        for row in rows if float(row["measured_throughput_rounds_s"]) > 0
    )


def main():
    rows = list(csv.DictReader(DATA.open(newline="")))
    train, holdout = [], []
    for row in rows:
        rep = int(row["run_id"].rsplit("r", 1)[1])
        (train if rep <= 3 else holdout).append(row)
    if not train or not holdout:
        raise SystemExit("Need calibration repetitions r1-r3 and holdout repetitions r4-r5")

    # One global multiplicative calibration, fitted only on r1-r3.
    factor = (sum(float(r["measured_throughput_rounds_s"]) for r in train)
              / sum(float(r["predicted_throughput_rounds_s"]) for r in train))
    for row in rows:
        row["predicted_throughput_calibrated_rounds_s"] = str(
            float(row["predicted_throughput_rounds_s"]) * factor)

    raw_plot = ROOT / "throughput.png"
    raw_backup = ROOT / "throughput_raw.png"
    if raw_plot.exists() and not raw_backup.exists():
        shutil.copy2(raw_plot, raw_backup)

    fig, ax = plt.subplots(figsize=(7, 6))
    colors = {"0.0": "#2878b5", "0.5": "#269b83", "1.0": "#cf4d4d"}
    markers = {"5": "o", "20": "^"}
    for frac, label in (("0.0", "Mouse"), ("0.5", "Mixed"), ("1.0", "Elephant")):
        for n in ("5", "20"):
            group = [r for r in rows if r["fraction"] == frac and r["N"] == n]
            if group:
                ax.scatter(
                    [float(r["predicted_throughput_calibrated_rounds_s"]) for r in group],
                    [float(r["measured_throughput_rounds_s"]) for r in group],
                    color=colors[frac], marker=markers[n], s=52, alpha=0.75,
                    label=f"{label}, N={n}",
                )
    all_x = [float(r["predicted_throughput_calibrated_rounds_s"]) for r in rows]
    all_y = [float(r["measured_throughput_rounds_s"]) for r in rows]
    lo, hi = min(0.0, min(all_x), min(all_y)), max(max(all_x), max(all_y))
    ax.plot([lo, hi], [lo, hi], "--", color="#333", lw=1.2)
    ax.set_xlabel("Calibrated CAP throughput (rounds/s)")
    ax.set_ylabel("Measured throughput (rounds/s)")
    ax.set_title(f"CAP throughput, calibrated on r1–r3 (factor {factor:.3f})\n"
                 f"Held-out r4–r5 MAPE: {mape(holdout, 'predicted_throughput_calibrated_rounds_s'):.1f}%")
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=False, fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(raw_plot, dpi=220, bbox_inches="tight")
    plt.close(fig)

    columns = list(rows[0])
    with DATA.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)

    report = {
        "method": "single global multiplicative calibration, fit on repetitions r1-r3",
        "factor": factor,
        "raw_train_mape_percent": mape(train, "predicted_throughput_rounds_s"),
        "calibrated_train_mape_percent": mape(train, "predicted_throughput_calibrated_rounds_s"),
        "raw_holdout_mape_percent": mape(holdout, "predicted_throughput_rounds_s"),
        "calibrated_holdout_mape_percent": mape(holdout, "predicted_throughput_calibrated_rounds_s"),
        "raw_all_mape_percent": mape(rows, "predicted_throughput_rounds_s"),
        "calibrated_all_mape_percent": mape(rows, "predicted_throughput_calibrated_rounds_s"),
        "training_repetitions": ["r1", "r2", "r3"],
        "holdout_repetitions": ["r4", "r5"],
    }
    (ROOT / "throughput_calibration.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
