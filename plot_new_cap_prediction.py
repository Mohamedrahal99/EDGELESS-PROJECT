#!/usr/bin/env python3
"""Compare CAP-model predictions with measurements in the *-new-cap runs.

Predictions use the CAP queueing equations with zero think time and the set of
requests concurrently in inference on the same node. Thus the active-agent
count excludes agents that are thinking. Measured response is per-round
latency; measured throughput is completed rounds per node-second.
"""
import json
import os
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = "results"
FRACTIONS = ("0.0", "0.5", "1.0")
NODES = {
    "571955b1-3001-4b74-9fcd-b7f916c8b305": "mohamed-1",
    "f289cd1a-0751-11f1-8aac-3c6d660fc501": "orin-20",
    "f289cd1a-0751-11f1-8aac-3c6d660fc502": "orin-21",
    "f289cd1a-0751-11f1-8aac-3c6d660fc503": "orin-22",
    "f289cd1a-0751-11f1-8aac-3c6d660fc504": "orin-23",
    "f289cd1a-0751-11f1-8aac-3c6d660fc505": "orin-24",
}
CAPACITY = {"orin-20": 0.30}
SERVICE = {"mouse": 1.551, "elephant": 6.268}
CV = 0.30
THINK_S = 18.0


def placement(path):
    mapping = {}
    with open(path) as f:
        for line in f:
            m = re.search(r"resource ollama -> node (\S+) \(workflow ([0-9a-f-]+)", line)
            if m:
                mapping[m.group(2)] = NODES.get(m.group(1), m.group(1)[-4:])
            else:
                m = re.search(r"-> node (\S+) \(workflow ([0-9a-f-]+)", line)
                if m:
                    mapping.setdefault(m.group(2), NODES.get(m.group(1), m.group(1)[-4:]))
    return mapping


def cap_response(classes, capacity):
    """CAP predict_on fixed point for workflows live on a node."""
    # Group only agents with the same service demand and CV, as the Rust model does.
    keys, pop = [], []
    for cls in classes:
        key = (SERVICE[cls] / capacity, CV)
        if key not in keys:
            keys.append(key)
            pop.append(0)
        pop[keys.index(key)] += 1
    service = np.array([k[0] for k in keys])
    r = service.copy()
    x = np.array(pop, dtype=float) / (THINK_S + service)
    occupancy = x * r
    utilization = x * service
    for _ in range(1000):
        nr = np.empty_like(r)
        for j in range(len(r)):
            own = (pop[j] - 1) / pop[j]
            q = 0.0
            for k in range(len(r)):
                scale = own if j == k else 1.0
                residual = (CV * CV - 1.0) / 2.0
                q += service[k] * scale * (occupancy[k] + utilization[k] * residual)
            target = service[j] + q
            nr[j] = 0.5 * r[j] + 0.5 * target
        delta = np.max(np.abs(nr - r))
        r = nr
        x = np.array(pop, dtype=float) / (THINK_S + r)
        occupancy = x * r
        utilization = x * service
        if delta < 1e-9:
            break
    total_rate = float(sum(x[i] * pop[i] for i in range(len(keys))))
    return {key: (r[i], total_rate) for i, key in enumerate(keys)}


def main():
    points = []
    for frac in FRACTIONS:
        folder = os.path.join(ROOT, f"{frac}-new-cap")
        for name in sorted(os.listdir(folder)):
            if not name.endswith("_summary.json"):
                continue
            base = os.path.join(folder, name[:-len("summary.json")])
            with open(base + "summary.json") as f:
                summary = json.load(f)
            rounds = pd.read_csv(base + "rounds.csv")
            rounds = rounds[rounds.latency_s.notna()].copy()
            wfhost = placement(base + "placement.txt")
            rounds["node"] = rounds.wf_id.map(wfhost)
            rounds = rounds[rounds.node.notna()].copy()
            rounds["end"] = rounds.t_send_unix + rounds.latency_s

            for node, group in rounds.groupby("node"):
                starts = group.t_send_unix.to_numpy()
                ends = group.end.to_numpy()
                classes = group.agent_class.to_numpy()
                predictions = []
                active_counts = []
                pred_rates = []
                capacity = CAPACITY.get(node, 1.0)
                life = group.groupby("wf_id").agg(
                    t0=("t_send_unix", "min"), t1=("end", "max"),
                    cls=("agent_class", "first"))
                for i, t in enumerate(starts):
                    active = (starts <= t) & (ends >= t)
                    # CAP's prediction population includes live workflows, including
                    # those currently thinking. The color count below only includes
                    # requests active in inference.
                    live = life[(life.t0 <= t) & (life.t1 >= t)]
                    result = cap_response(live.cls.tolist(), capacity)
                    key = (SERVICE[classes[i]] / capacity, CV)
                    pred_response, system_rate = result[key]
                    predictions.append(pred_response)
                    active_counts.append(int(active.sum()))
                    pred_rates.append(system_rate)

                # Throughput observations are node-level across the run; compare
                # with the mean CAP system rate over that node's request arrivals.
                duration = max(float(group.end.max() - group.t_send_unix.min()), 1e-9)
                measured_rate = len(group) / duration
                predicted_rate = float(np.mean(pred_rates))
                for (_, row), pred, count in zip(group.iterrows(), predictions, active_counts):
                    points.append({
                        "fraction": frac, "run": summary["run_id"], "node": node,
                        "agent_class": row.agent_class, "active_inference_agents": count,
                        "predicted_response_s": pred, "measured_response_s": row.latency_s,
                        "predicted_throughput_rounds_s": predicted_rate,
                        "measured_throughput_rounds_s": measured_rate,
                    })

    df = pd.DataFrame(points)
    os.makedirs(os.path.join(ROOT, "new-cap-analysis"), exist_ok=True)
    out = os.path.join(ROOT, "new-cap-analysis")
    df.to_csv(os.path.join(out, "predicted_vs_measured.csv"), index=False)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    cmap = plt.get_cmap("viridis")
    throughput = df.groupby(["fraction", "run", "node"], as_index=False).agg(
        predicted_throughput_rounds_s=("predicted_throughput_rounds_s", "first"),
        measured_throughput_rounds_s=("measured_throughput_rounds_s", "first"),
        active_inference_agents=("active_inference_agents", "mean"))
    for ax, xcol, ycol, xlabel, ylabel, plot_data in (
        (axes[0], "predicted_response_s", "measured_response_s",
         "Predicted response time (s)", "Measured response time (s)", df),
        (axes[1], "predicted_throughput_rounds_s", "measured_throughput_rounds_s",
         "Predicted throughput (rounds/s)", "Measured throughput (rounds/s)", throughput),
    ):
        sc = ax.scatter(plot_data[xcol], plot_data[ycol], c=plot_data.active_inference_agents,
                        cmap=cmap, s=22, alpha=0.65, edgecolors="none")
        lo = max(0.0, min(df[xcol].min(), df[ycol].min()))
        hi = max(df[xcol].max(), df[ycol].max())
        ax.plot([lo, hi], [lo, hi], color="#333333", lw=1.2, ls="--")
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.25)
        fig.colorbar(sc, ax=ax, label="Agents active in inference")
    fig.suptitle("New CAP model predictions vs measurements\n"
                 "Inference-active population excludes thinking time")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "predicted_vs_measured.png"), dpi=220)
    print(f"Wrote {len(df)} round-level rows to {out}")


if __name__ == "__main__":
    main()
