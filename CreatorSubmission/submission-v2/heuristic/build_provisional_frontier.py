#!/usr/bin/env python3
"""Build an explicitly provisional cost frontier with quality scenarios.

This is not a counterfactual quality estimate. Router interventions are ranked
by estimated row-level dollar saving and adopted from 0% to 100%. The two
quality columns are scenario endpoints:

* optimistic: routing causes no quality change;
* pessimistic: every adopted row receives outcome zero.

The real quality estimate remains blank until the evaluator has sufficient
counterfactual support.

Usage:
  python3 scripts/build_provisional_frontier.py \
      export/ --output results/frontier.csv

The current quality-gated router runs directly by default. ``--routes`` accepts
only an explicitly versioned ``cache_quality_gate_v1`` artifact.
"""

import argparse
import csv
import json
from pathlib import Path

from cost_model_v2 import recover_prefix_calls, trajectory_cost_detail
from evaluate_router import build_route_records
from load_trajectories import iter_requests
from quality_gate import execution_metrics


FIELDNAMES = (
    "point_type",
    "policy",
    "adopt_fraction",
    "adopted_rows",
    "candidate_rows",
    "calls_changed",
    "estimated_input_cost_usd",
    "saving_vs_logged_pct",
    "observed_logged_Y_execution",
    "quality_estimate",
    "quality_optimistic_scenario",
    "quality_pessimistic_scenario",
    "quality_status",
    "ranking_rule",
)


def load_routes(path):
    records = [json.loads(line) for line in Path(path).open(encoding="utf-8") if line.strip()]
    by_id = {record["line_id"]: record for record in records}
    if len(by_id) != len(records):
        raise ValueError("duplicate line_id in route file")
    return by_id


def changed_call_count(record, route_key="route"):
    source = record["starting_model"]
    if route_key == "route":
        route = record["route"]
    else:
        route = [record["baseline_model"]] * record["n_recovered_calls_estimated"]
    return sum(model != source for model in route)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("export", nargs="?", default="export/")
    parser.add_argument(
        "--routes",
        default=None,
        help="optional cache_quality_gate_v1 route artifact; default runs router directly",
    )
    parser.add_argument("--output", default="results/frontier.csv")
    return parser.parse_args()


def main():
    args = parse_args()
    output_path = Path(args.output)

    requests = [request for _, _, request in iter_requests(args.export)]
    routes = load_routes(args.routes) if args.routes else build_route_records(requests)
    if set(routes) != set(range(len(requests))):
        raise ValueError("route line_ids do not match dataset rows")
    if any(
        record.get("router_policy") != "cache_quality_gate_v1"
        for record in routes.values()
    ):
        raise ValueError(
            "routes were not produced by cache_quality_gate_v1; rerun the router"
        )

    outcomes = {
        line_id: execution_metrics(request)["Y_execution"]
        for line_id, request in enumerate(requests)
    }
    observed_quality = sum(outcomes.values()) / len(requests)
    row_costs = {}
    for line_id, request in enumerate(requests):
        record = routes[line_id]
        calls = recover_prefix_calls(request)
        source = request["model"]
        logged = trajectory_cost_detail(calls, [source] * len(calls))
        routed = trajectory_cost_detail(calls, record["route"])
        baseline = trajectory_cost_detail(
            calls, [record["baseline_model"]] * len(calls)
        )
        row_costs[line_id] = {
            "logged": logged.estimated_cost_usd,
            "routed": routed.estimated_cost_usd,
            "baseline": baseline.estimated_cost_usd,
        }
    logged_cost = sum(cost["logged"] for cost in row_costs.values())

    candidates = []
    for line_id, record in routes.items():
        saving = row_costs[line_id]["logged"] - row_costs[line_id]["routed"]
        if changed_call_count(record) > 0 and saving > 0:
            candidates.append((saving, line_id))
    candidates.sort(key=lambda value: (-value[0], value[1]))

    rows = []
    for step in range(11):
        fraction = step / 10
        count = int(round(fraction * len(candidates)))
        adopted = {line_id for _, line_id in candidates[:count]}
        adopted_saving = sum(saving for saving, line_id in candidates if line_id in adopted)
        cost = logged_cost - adopted_saving
        pessimistic = sum(
            outcome for line_id, outcome in outcomes.items() if line_id not in adopted
        ) / len(requests)
        calls_changed = sum(changed_call_count(routes[line_id]) for line_id in adopted)
        rows.append({
            "point_type": "adoption_sweep",
            "policy": "cache_quality_gate",
            "adopt_fraction": f"{fraction:.1f}",
            "adopted_rows": count,
            "candidate_rows": len(candidates),
            "calls_changed": calls_changed,
            "estimated_input_cost_usd": f"{cost:.6f}",
            "saving_vs_logged_pct": f"{(1 - cost / logged_cost) * 100:.4f}",
            "observed_logged_Y_execution": f"{observed_quality:.6f}",
            "quality_estimate": "",
            "quality_optimistic_scenario": f"{observed_quality:.6f}",
            "quality_pessimistic_scenario": f"{pessimistic:.6f}",
            "quality_status": "scenario_envelope_not_estimate",
            "ranking_rule": "descending estimated row-level dollar saving",
        })

    rows.append({
        "point_type": "reference",
        "policy": "logged",
        "adopt_fraction": "",
        "adopted_rows": 0,
        "candidate_rows": 0,
        "calls_changed": 0,
        "estimated_input_cost_usd": f"{logged_cost:.6f}",
        "saving_vs_logged_pct": "0.0000",
        "observed_logged_Y_execution": f"{observed_quality:.6f}",
        "quality_estimate": f"{observed_quality:.6f}",
        "quality_optimistic_scenario": f"{observed_quality:.6f}",
        "quality_pessimistic_scenario": f"{observed_quality:.6f}",
        "quality_status": "observed_reference",
        "ranking_rule": "logged policy reference",
    })

    baseline_cost = sum(cost["baseline"] for cost in row_costs.values())
    baseline_changed = {
        line_id for line_id, record in routes.items()
        if record["baseline_model"] != record["starting_model"]
    }
    baseline_pessimistic = sum(
        outcome for line_id, outcome in outcomes.items() if line_id not in baseline_changed
    ) / len(requests)
    rows.append({
        "point_type": "reference",
        "policy": "starter_baseline_v2",
        "adopt_fraction": "",
        "adopted_rows": len(baseline_changed),
        "candidate_rows": len(baseline_changed),
        "calls_changed": sum(changed_call_count(routes[line_id], "baseline") for line_id in baseline_changed),
        "estimated_input_cost_usd": f"{baseline_cost:.6f}",
        "saving_vs_logged_pct": f"{(1 - baseline_cost / logged_cost) * 100:.4f}",
        "observed_logged_Y_execution": f"{observed_quality:.6f}",
        "quality_estimate": "",
        "quality_optimistic_scenario": f"{observed_quality:.6f}",
        "quality_pessimistic_scenario": f"{baseline_pessimistic:.6f}",
        "quality_status": "scenario_envelope_not_estimate",
        "ranking_rule": "starter baseline reference",
    })

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)

    print(f"wrote {output_path} ({len(rows)} rows)")
    print("WARNING: quality columns are optimistic/pessimistic scenarios, not estimates")
    print(
        f"logged cost=${logged_cost:.4f}; full router cost=${rows[10]['estimated_input_cost_usd']}; "
        f"full saving={rows[10]['saving_vs_logged_pct']}%"
    )


if __name__ == "__main__":
    main()
