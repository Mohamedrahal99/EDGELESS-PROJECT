#!/usr/bin/env python3
"""Make three CAP-vs-measurement plots from a single-node experiment.

Run after campaign.sh has written CAP_SELECTED_PREDICTION records to each
*_placement.txt file and driver.py has written *_lifecycle.csv and round
timestamps. Each run's final placement prediction is compared with the mean
response time for that predicted class, plus throughput and occupancy measured
after the final population has settled and before any agent leaves it.
"""
import argparse
import csv
from collections import Counter
import json
import math
import re
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


CAP_TAG = "CAP_SELECTED_PREDICTION"
NODE_LINE = re.compile(r"resource ollama -> node ([^\s]+) \(workflow ([0-9a-fA-F-]+)")
WORKFLOW_LINE = re.compile(r"workflow_id=([0-9a-fA-F-]+)")
KV = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)=([^\s]+)")
FRACTION = re.compile(r"(0\.0|0\.5|1\.0)-new-cap")
POPULATION = re.compile(r"_N(\d+)_")
COLORS = {"0.0": "#2878b5", "0.5": "#269b83", "1.0": "#cf4d4d"}
MARKERS = {5: "o", 20: "^"}


def read_csv(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def number(row, field, default=math.nan):
    try:
        return float(row.get(field, ""))
    except (TypeError, ValueError):
        return default


def get_fraction(path, summary_config=None):
    for part in path.parts:
        match = FRACTION.search(part)
        if match:
            return match.group(1)
    value = (summary_config or {}).get("elephant_frac")
    if value is not None:
        return f"{float(value):.1f}"
    return "unknown"


def get_n(run_id, summary_config=None):
    match = POPULATION.search(run_id)
    if match:
        return int(match.group(1))
    return int((summary_config or {}).get("sessions", 0))


def load_run(placement_path, warmup_s):
    run_id = placement_path.name.removesuffix("_placement.txt")
    prefix = placement_path.parent / run_id
    rounds_path = Path(str(prefix) + "_rounds.csv")
    lifecycle_path = Path(str(prefix) + "_lifecycle.csv")
    summary_path = Path(str(prefix) + "_summary.json")
    if not rounds_path.exists() or not lifecycle_path.exists() or not summary_path.exists():
        return [], []
    with summary_path.open() as f:
        summary_config = json.load(f).get("config", {})
    if warmup_s is None:
        warmup_s = (float(summary_config.get("settle_s", 5.0))
                    if summary_config.get("schedule") else 15.0)
    fraction = get_fraction(placement_path, summary_config)
    population_size = get_n(run_id, summary_config)
    if fraction not in COLORS or population_size not in MARKERS:
        return [], []

    node_by_wf = {}
    predictions = []
    with placement_path.open(errors="replace") as f:
        for line in f:
            node_match = NODE_LINE.search(line)
            if node_match:
                node_by_wf[node_match.group(2)] = node_match.group(1)
            if CAP_TAG not in line:
                continue
            payload = line[line.index(CAP_TAG) + len(CAP_TAG):]
            record = {k: v for k, v in KV.findall(payload)}
            workflow = record.get("workflow_id")
            if not workflow:
                continue
            record["workflow_id"] = workflow
            predictions.append(record)

    if not predictions:
        return [], []

    rounds = read_csv(rounds_path)
    lifecycle = read_csv(lifecycle_path)
    if rounds and "t_recv_unix" not in rounds[0]:
        raise SystemExit(f"{rounds_path} has no t_recv_unix; use the updated driver")
    by_wf = {}
    for row in rounds:
        wf = row.get("wf_id", "")
        if wf:
            by_wf.setdefault(wf, []).append(row)
    life = {}
    for row in lifecycle:
        wf = row.get("wf_id", "")
        ts = number(row, "timestamp_unix")
        if not wf or not math.isfinite(ts):
            continue
        pair = life.setdefault(wf, {})
        pair[row.get("event", "")] = ts

    predictions.sort(key=lambda p: number(p, "timestamp_unix"))
    required = ("predicted_response_s", "predicted_total_throughput",
                "predicted_inference_agents", "predicted_thinking_agents", "population")
    anchor_node = predictions[-1].get("node_id", "")
    def on_node(other_wf):
        # This analyzer targets single-node validation runs. The explicit
        # mapping still keeps requests on other nodes out if they are present.
        return node_by_wf.get(other_wf, anchor_node) == anchor_node

    node_life = {}
    for other_wf, bounds in life.items():
        if not on_node(other_wf):
            continue
        start = bounds.get("start", math.nan)
        stop = bounds.get("stop", math.nan)
        if math.isfinite(start):
            node_life[other_wf] = (start, stop)

    class_by_wf = {}
    for other_wf, rows in by_wf.items():
        for row in rows:
            if row.get("agent_class"):
                class_by_wf[other_wf] = row["agent_class"]
                break

    def class_mix_at(timestamp):
        return Counter(class_by_wf[other_wf]
                       for other_wf, (start, stop) in node_life.items()
                       if other_wf in class_by_wf and start <= timestamp
                       and (not math.isfinite(stop) or timestamp < stop))

    end_candidates = [stop for _, stop in node_life.values() if math.isfinite(stop)]
    run_end = max(end_candidates, default=-math.inf)
    # Select a prediction that actually has a stable measurement interval.
    # The final log entry can occur at shutdown/restart and have no usable
    # post-prediction observations. Exclude windows crossed by any lifecycle
    # start or stop so the population represented by CAP remains unchanged.
    choices = []
    for candidate in predictions:
        missing = [key for key in required if not math.isfinite(number(candidate, key))]
        if missing:
            continue
        if abs(number(candidate, "predicted_inference_agents")
               + number(candidate, "predicted_thinking_agents")
               - number(candidate, "population")) > 0.01:
            continue
        ts = number(candidate, "timestamp_unix")
        node_id = candidate.get("node_id", "")
        wf = candidate["workflow_id"]
        if not math.isfinite(ts):
            continue
        wf_rows = [r for r in by_wf.get(wf, [])
                   if number(r, "t_send_unix") >= ts
                   and math.isfinite(number(r, "latency_s"))
                   and number(r, "latency_s") > 0
                   and number(r, "timed_out", 0) == 0
                   and number(r, "attempts", 1) == 1
                   and number(r, "instrumentation", 0) == 0]
        wf_rows.sort(key=lambda r: number(r, "t_send_unix"))
        first_request = number(wf_rows[0], "t_send_unix") if wf_rows else math.inf
        stable_start = max(ts + warmup_s, first_request)
        changes = [t for start, stop in node_life.values() for t in (start, stop)
                   if math.isfinite(t) and t > ts]
        stable_end = min(changes, default=run_end)
        duration = stable_end - stable_start
        if duration < 30:
            continue
        active_population = sum(1 for start, stop in node_life.values()
                                if start <= stable_start
                                and (not math.isfinite(stop) or stable_start < stop))
        if abs(active_population - number(candidate, "population")) > 0.5:
            continue
        # A constant total N is not enough for mixed workloads: CAP's total
        # throughput depends on the class composition too. Require that mix to
        # remain unchanged across the full observation window.
        mix_start = class_mix_at(stable_start)
        mix_end = class_mix_at(max(stable_start, stable_end - 1e-6))
        if mix_start != mix_end:
            continue
        choices.append((duration, candidate, stable_start, stable_end, wf, node_id))
    if not choices:
        return [], predictions
    duration, pred, stable_start, stable_end, wf, node_id = max(choices, key=lambda x: x[0])

    # Mean latency is calculated from successful class-matched completions
    # inside this population-stable interval.
    valid_rounds = []
    response_rows = []
    active_agent_seconds = 0.0
    for other_wf, rows in by_wf.items():
        if not on_node(other_wf):
            continue
        for row in rows:
            start = number(row, "t_send_unix")
            end = number(row, "t_recv_unix")
            if not (math.isfinite(start) and math.isfinite(end) and end > start):
                continue
            overlap = max(0.0, min(end, stable_end) - max(start, stable_start))
            normal = (number(row, "timed_out", 0) == 0
                      and number(row, "attempts", 1) == 1
                      and number(row, "instrumentation", 0) == 0)
            # Match the user-request population used for throughput; CAP's
            # prediction does not include instrumentation or retry occupancy.
            if normal:
                active_agent_seconds += overlap
            # Throughput counts completion events within the window; a request
            # that began just before the window still completes inside it.
            if normal and stable_start <= end <= stable_end:
                valid_rounds.append(row)
                if row.get("agent_class") == pred.get("agent_class"):
                    response_rows.append(row)

    measured_active = active_agent_seconds / duration
    population_agent_seconds = sum(max(0.0, min(stop if math.isfinite(stop) else stable_end, stable_end)
                                       - max(start, stable_start))
                                   for start, stop in node_life.values())
    measured_population = population_agent_seconds / duration
    measured_thinking = max(0.0, measured_population - measured_active)
    measured_throughput = len(valid_rounds) / duration

    measured_response = (sum(number(r, "latency_s") for r in response_rows) / len(response_rows)
                         if response_rows else math.nan)

    points = [{
        "run_id": run_id,
        "fraction": fraction,
        "N": population_size,
        "workflow_id": wf,
        "node_id": node_id,
        "steady_window_start_unix": stable_start,
        "steady_window_end_unix": stable_end,
        "population": number(pred, "population"),
        "predicted_response_s": number(pred, "predicted_response_s"),
        "measured_response_s": measured_response,
        "measured_response_rounds": len(response_rows),
        "predicted_throughput_rounds_s": number(pred, "predicted_total_throughput"),
        "measured_throughput_rounds_s": measured_throughput,
        "predicted_inference_agents": number(pred, "predicted_inference_agents"),
        "measured_inference_agents": measured_active,
        "predicted_thinking_agents": number(pred, "predicted_thinking_agents"),
        "measured_thinking_agents": measured_thinking,
        "measured_population": measured_population,
    }]
    return points, predictions


def metrics(predicted, measured):
    pairs = [(x, y) for x, y in zip(predicted, measured)
             if math.isfinite(x) and math.isfinite(y)]
    if not pairs:
        return {"n": 0, "MAE": math.nan, "RMSE": math.nan, "bias_measured_minus_predicted": math.nan}
    errors = [y - x for x, y in pairs]
    return {
        "n": len(pairs),
        "MAE": sum(abs(e) for e in errors) / len(errors),
        "RMSE": math.sqrt(sum(e * e for e in errors) / len(errors)),
        "bias_measured_minus_predicted": sum(errors) / len(errors),
    }


def plot_metric(points, out_path, x_key, y_key, xlabel, ylabel, title):
    data = [p for p in points if math.isfinite(p[x_key]) and math.isfinite(p[y_key])]
    fig, ax = plt.subplots(figsize=(7, 6))
    if not data:
        ax.text(0.5, 0.5, "No matched measurements in this run",
                ha="center", va="center", transform=ax.transAxes)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        fig.tight_layout()
        fig.savefig(out_path, dpi=220, bbox_inches="tight")
        plt.close(fig)
        return True
    for frac in ("0.0", "0.5", "1.0"):
        for n in (5, 20):
            subset = [p for p in data if p["fraction"] == frac and p["N"] == n]
            if subset:
                ax.scatter([p[x_key] for p in subset], [p[y_key] for p in subset],
                           color=COLORS[frac], marker=MARKERS[n], s=48, alpha=0.7,
                           edgecolors="none")
    lo = min(0.0, min(p[x_key] for p in data), min(p[y_key] for p in data))
    hi = max(max(p[x_key] for p in data), max(p[y_key] for p in data))
    ax.plot([lo, hi], [lo, hi], "--", color="#333333", lw=1.2)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, alpha=0.25)
    legend = [Line2D([], [], marker="o", ls="", color=COLORS[f], label=label)
              for f, label in (("0.0", "Mice only"), ("0.5", "Mixed"), ("1.0", "Elephant only"))]
    legend.extend(Line2D([], [], marker=MARKERS[n], ls="", color="#555555", label=f"N={n}")
                  for n in (5, 20))
    ax.legend(handles=legend, frameon=False, fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="results", help="directory containing run result folders")
    parser.add_argument("--out", default="results/cap-validation")
    parser.add_argument("--warmup-s", type=float, default=None,
                        help="override warm-up (default: driver settle time for schedules, 15 s otherwise)")
    args = parser.parse_args()

    points = []
    for placement in sorted(Path(args.root).rglob("*_placement.txt")):
        current, _ = load_run(placement, args.warmup_s)
        points.extend(current)
    if not points:
        raise SystemExit("No CAP prediction records found. Run the updated campaign and retain *_placement.txt logs.")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    columns = list(points[0])
    with (out / "cap_validation_points.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(points)

    figures = [
        ("response_time.png", "predicted_response_s", "measured_response_s",
         "Predicted response time (s)", "Measured mean response time (s)",
         "Response time: CAP vs measured"),
        ("throughput.png", "predicted_throughput_rounds_s", "measured_throughput_rounds_s",
         "Predicted throughput (rounds/s)", "Measured throughput (rounds/s)", "Throughput: CAP vs measured"),
        ("inference_agents.png", "predicted_inference_agents", "measured_inference_agents",
         "Predicted inference-active agents", "Measured inference-active agents",
         "Inference-active agents: CAP vs measured"),
    ]
    for filename, x, y, xlabel, ylabel, title in figures:
        plot_metric(points, out / filename, x, y, xlabel, ylabel, title)

    with (out / "accuracy.csv").open("w", newline="") as f:
        fields = ["fraction", "N", "metric", "n", "MAE", "RMSE",
                  "bias_measured_minus_predicted"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        groups = [("all", 0, points)]
        for fraction in ("0.0", "0.5", "1.0"):
            for n in (5, 20):
                subset = [p for p in points if p["fraction"] == fraction and p["N"] == n]
                if subset:
                    groups.append((fraction, n, subset))
        for fraction, n, subset in groups:
            for name, x, y, *_ in figures:
                result = metrics([p[x] for p in subset], [p[y] for p in subset])
                writer.writerow({"fraction": fraction, "N": n,
                                 "metric": name.removesuffix(".png"), **result})
    print(f"Wrote {len(points)} CAP placement comparisons to {out}")


if __name__ == "__main__":
    main()
