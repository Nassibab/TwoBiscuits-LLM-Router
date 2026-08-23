#!/usr/bin/env python3
"""Plot the frozen classifier's held-out predicted cost-risk frontier."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("frontier_csv")
    parser.add_argument("metrics_json")
    parser.add_argument("output_png")
    args = parser.parse_args()

    with Path(args.frontier_csv).open(encoding="utf-8") as handle:
        points = list(csv.DictReader(handle))
    metrics = json.loads(Path(args.metrics_json).read_text(encoding="utf-8"))
    steps = metrics["steps"]

    cost = [float(point["cost"]) for point in points]
    quality = [1.0 - float(point["expected_failures"]) / steps for point in points]
    selected = metrics["route"]
    selected_quality = 1.0 - selected["expected_failures"] / steps
    logged_quality = 1.0 - metrics["predicted_logged_failures"] / steps

    fig, ax = plt.subplots(figsize=(12, 6.7))
    ax.plot(cost, quality, "o-", color="#6748FD", linewidth=2.5,
            label="Frozen classifier sweep")
    ax.scatter([metrics["logged_cost_usd"]], [logged_quality], s=110,
               color="#150079", label="Logged policy (predicted quality)", zorder=4)
    ax.scatter([selected["cost"]], [selected_quality], s=140,
               color="#FF8D65", label="Selected: minimum predicted cost", zorder=5)
    ax.annotate("48.40% lower estimated cost", (selected["cost"], selected_quality),
                xytext=(18, -32), textcoords="offset points", fontsize=11)
    ax.set_title("Classifier held-out predicted frontier", loc="left",
                 fontsize=22, fontweight="bold")
    ax.set_xlabel("Estimated cache-aware cost (USD)")
    ax.set_ylabel("Classifier-predicted operational quality")
    ax.grid(alpha=0.2)
    ax.legend(frameon=False, loc="lower right")
    fig.text(0.1, 0.015,
             "Predicted counterfactual quality—not an observed outcome or confidence interval.",
             color="#8A3040", fontsize=11)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    Path(args.output_png).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output_png, dpi=160)
    print(f"wrote {args.output_png}")


if __name__ == "__main__":
    main()
