#!/usr/bin/env python3
"""Evaluate the quality-gated, cache-aware router.

By default the evaluator imports and runs ``cache_aware_router.py`` directly,
so evaluation cannot accidentally reuse stale cost-only routes. An optional
quality-gated route artifact can be supplied for an audit/reproduction run.
The evaluator recomputes all cost from source data and never trusts stored
totals. ``Y_execution`` and ``Q_execution`` describe logged execution only.
Counterfactual routed quality remains blank until a defensible estimator is
available. Sparse overlap is reported as ``insufficient_support`` rather than
silently converted to zero quality change.

Usage:
  python3 scripts/evaluate_router.py export/ --output results/evaluation.csv
  python3 scripts/evaluate_router.py export/ results/cache_aware_routes.jsonl
"""

import argparse
import csv
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from cache_aware_router import baseline_model_by_request, route_calls
from cost_model_v2 import (
    CostBreakdown,
    load_pricing,
    recover_prefix_calls,
    trajectory_cost_detail,
)
from load_trajectories import iter_requests
from quality_gate import execution_metrics


SIZE_THRESHOLDS = (8000, 14000, 20000, 30000, 50000)
WORKSPACE_RE = re.compile(r"PII_(?:CHANNEL|PROJECT|COMPANY)_\w+")
SIGNALS = ("Y_execution", "Q_execution")
MIN_TARGET_SUPPORT = 50
MIN_MATCHED_COVERAGE = 0.50
MIN_BLOCK_N = 3

FIELDNAMES = (
    "split",
    "policy",
    "quality_signal",
    "n_rows",
    "n_recovered_calls_estimated",
    "calls_changed",
    "model_switches",
    "estimated_input_cost_usd",
    "saving_vs_logged_pct",
    "estimated_cache_read_share",
    "observed_logged_quality",
    "estimated_routed_quality",
    "quality_delta",
    "quality_ci_low",
    "quality_ci_high",
    "matched_source_rows",
    "total_source_rows",
    "matched_coverage",
    "target_model_support",
    "matched_target_rows",
    "quality_status",
    "notes",
)


def as_text(value):
    if isinstance(value, str):
        return value
    if value is None:
        return ""
    return json.dumps(value, sort_keys=True, ensure_ascii=False)


def bucket(value, thresholds=SIZE_THRESHOLDS):
    for index, threshold in enumerate(thresholds):
        if value < threshold:
            return index
    return len(thresholds)


def content_text(item):
    content = item.get("content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(
            as_text(part.get("text", part.get("content", "")))
            if isinstance(part, dict) else as_text(part)
            for part in content
        )
    return as_text(content)


def blocking_key(request):
    opening = " ".join(content_text(item) for item in request.get("input", [])[:3])
    workspace = "|".join(sorted(set(WORKSPACE_RE.findall(opening)))[:3])
    tokens = len(json.dumps(request.get("input", []), ensure_ascii=False)) // 4
    return workspace, bucket(tokens)


def load_route_records(path):
    records = [json.loads(line) for line in Path(path).open(encoding="utf-8") if line.strip()]
    by_id = {record["line_id"]: record for record in records}
    if len(by_id) != len(records):
        raise ValueError("route file contains duplicate line_id values")
    return by_id


def build_route_records(requests):
    """Run the current router directly and return evaluator-ready records."""
    pricing = load_pricing()
    support = Counter(request["model"] for request in requests)
    baseline_models = baseline_model_by_request(requests)
    records = {}
    for line_id, request in enumerate(requests):
        calls = recover_prefix_calls(request)
        routed = route_calls(
            calls,
            request["model"],
            pricing=pricing,
            model_support=support,
        )
        records[line_id] = {
            "line_id": line_id,
            "starting_model": request["model"],
            "n_recovered_calls_estimated": len(calls),
            "route": routed.route,
            "switch_index": routed.switch_index,
            "selected_target": routed.selected_target,
            "baseline_model": baseline_models[id(request)],
            "router_policy": "cache_quality_gate_v1",
        }
    return records


def deterministic_splits(n_rows):
    ids = list(range(n_rows))
    random.seed(0)
    random.shuffle(ids)
    midpoint = n_rows // 2
    return {
        "public_all": set(ids),
        "public_half_a": set(ids[:midpoint]),
        "public_half_b": set(ids[midpoint:]),
    }


def support_stats(selected, rows_by_id, split_ids):
    """Workspace+size overlap for the policy's changed source→target rows."""
    if not selected:
        return {
            "matched_source": 0,
            "total_source": 0,
            "coverage": "",
            "target_support": 0,
            "matched_target": 0,
        }

    model_block_rows = defaultdict(list)
    for line_id in split_ids:
        row = rows_by_id[line_id]
        model_block_rows[(row["request"]["model"], row["block"])].append(line_id)

    matched_source = 0
    target_ids = set()
    all_target_ids = set()
    for line_id, source, target in selected:
        block = rows_by_id[line_id]["block"]
        source_rows = model_block_rows[(source, block)]
        target_rows = model_block_rows[(target, block)]
        all_target_ids.update(
            candidate_id for (model, _), ids in model_block_rows.items()
            if model == target for candidate_id in ids
        )
        if len(source_rows) >= MIN_BLOCK_N and len(target_rows) >= MIN_BLOCK_N:
            matched_source += 1
            target_ids.update(target_rows)

    total_source = len(selected)
    return {
        "matched_source": matched_source,
        "total_source": total_source,
        "coverage": matched_source / total_source if total_source else "",
        "target_support": len(all_target_ids),
        "matched_target": len(target_ids),
    }


def policy_quality_status(policy, support):
    if policy == "logged":
        return "observed_reference", "Observed logged outcome; no counterfactual required."
    if support["total_source"] == 0:
        return "no_intervention", "Policy made no model changes in this split."
    if (
        support["target_support"] < MIN_TARGET_SUPPORT
        or support["coverage"] == ""
        or support["coverage"] < MIN_MATCHED_COVERAGE
    ):
        return (
            "insufficient_support",
            "Counterfactual quality left blank: target support or matched coverage is below the predeclared threshold.",
        )
    return "pending_estimator", "Support gate passed; counterfactual estimator not implemented yet."


def evaluate_split(split_name, split_ids, rows_by_id):
    policies = (
        ("logged", "adjacent"),
        ("starter_baseline_v2", "adjacent"),
        ("cache_quality_gate", "adjacent"),
        ("cache_quality_gate_no_cache_sensitivity", "none"),
    )
    aggregates = {}
    selected_by_policy = defaultdict(list)
    observed = Counter()
    n_recovered = 0

    for policy, _ in policies:
        aggregates[policy] = {
            "cost": CostBreakdown(),
            "calls_changed": 0,
        }

    for line_id in sorted(split_ids):
        row = rows_by_id[line_id]
        request = row["request"]
        record = row["route_record"]
        calls = recover_prefix_calls(request)
        source = request["model"]
        logged_route = [source] * len(calls)
        routes = {
            "logged": logged_route,
            "starter_baseline_v2": [record["baseline_model"]] * len(calls),
            "cache_quality_gate": record["route"],
            "cache_quality_gate_no_cache_sensitivity": record["route"],
        }
        if len(record["route"]) != len(calls):
            raise ValueError(f"line {line_id}: route length does not match recovered calls")
        if not record["route"] or record["route"][0] != source:
            raise ValueError(f"line {line_id}: first routed model does not equal starting model")
        if sum(a != b for a, b in zip(record["route"], record["route"][1:])) > 1:
            raise ValueError(f"line {line_id}: more than one routed model switch")

        n_recovered += len(calls)
        signals = row["signals"]
        for signal in SIGNALS:
            observed[signal] += signals[signal]

        for policy, cache_mode in policies:
            route = routes[policy]
            detail = trajectory_cost_detail(calls, route, cache_mode=cache_mode)
            aggregates[policy]["cost"].add(detail)
            aggregates[policy]["calls_changed"] += sum(
                routed_model != logged_model
                for routed_model, logged_model in zip(route, logged_route)
            )
            target = next((model for model in route if model != source), None)
            if target is not None:
                selected_by_policy[policy].append((line_id, source, target))

    logged_cost = aggregates["logged"]["cost"].estimated_cost_usd
    csv_rows = []
    for policy, _ in policies:
        aggregate = aggregates[policy]
        cost = aggregate["cost"]
        support = support_stats(selected_by_policy[policy], rows_by_id, split_ids)
        quality_status, notes = policy_quality_status(policy, support)
        for signal in SIGNALS:
            observed_rate = observed[signal] / len(split_ids) if split_ids else 0.0
            is_logged = policy == "logged"
            csv_rows.append({
                "split": split_name,
                "policy": policy,
                "quality_signal": signal,
                "n_rows": len(split_ids),
                "n_recovered_calls_estimated": n_recovered,
                "calls_changed": aggregate["calls_changed"],
                "model_switches": cost.model_switches,
                "estimated_input_cost_usd": f"{cost.estimated_cost_usd:.6f}",
                "saving_vs_logged_pct": f"{(1 - cost.estimated_cost_usd / logged_cost) * 100:.4f}" if logged_cost else "",
                "estimated_cache_read_share": f"{cost.cache_read_share:.6f}",
                "observed_logged_quality": f"{observed_rate:.6f}",
                "estimated_routed_quality": f"{observed_rate:.6f}" if is_logged else "",
                "quality_delta": "0.000000" if is_logged else "",
                "quality_ci_low": "",
                "quality_ci_high": "",
                "matched_source_rows": support["matched_source"],
                "total_source_rows": support["total_source"],
                "matched_coverage": f"{support['coverage']:.6f}" if support["coverage"] != "" else "",
                "target_model_support": support["target_support"],
                "matched_target_rows": support["matched_target"],
                "quality_status": quality_status,
                "notes": notes,
            })
    return csv_rows


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("export", nargs="?", default="export/")
    parser.add_argument(
        "routes",
        nargs="?",
        default=None,
        help="optional cache_quality_gate_v1 route artifact; default runs router directly",
    )
    parser.add_argument("--output", default="results/evaluation.csv")
    return parser.parse_args()


def main():
    args = parse_args()
    requests = [request for _, _, request in iter_requests(args.export)]
    route_records = (
        load_route_records(args.routes)
        if args.routes
        else build_route_records(requests)
    )
    expected_ids = set(range(len(requests)))
    if set(route_records) != expected_ids:
        raise ValueError("route line_ids do not exactly match dataset row ids")
    if any(
        record.get("router_policy") != "cache_quality_gate_v1"
        for record in route_records.values()
    ):
        raise ValueError(
            "routes were not produced by cache_quality_gate_v1; rerun the router"
        )

    rows_by_id = {
        line_id: {
            "request": request,
            "route_record": route_records[line_id],
            "signals": execution_metrics(request),
            "block": blocking_key(request),
        }
        for line_id, request in enumerate(requests)
    }

    output_rows = []
    for split_name, split_ids in deterministic_splits(len(requests)).items():
        output_rows.extend(evaluate_split(split_name, split_ids, rows_by_id))

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(output_rows)

    print(f"wrote {output_path} ({len(output_rows)} rows)")
    print("execution quality is an observed logged outcome; routed quality remains blank unless identified")
    for row in output_rows:
        if row["split"] == "public_all" and row["quality_signal"] == "Y_execution":
            print(
                f"{row['policy']}: cost=${row['estimated_input_cost_usd']} "
                f"saving={row['saving_vs_logged_pct']}% quality_status={row['quality_status']}"
            )


if __name__ == "__main__":
    main()
