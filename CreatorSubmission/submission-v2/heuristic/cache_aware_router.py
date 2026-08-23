#!/usr/bin/env python3
"""Sequential, quality-gated and cache-aware router.

The logged model is locked for the first recovered call. Later calls consider
strictly cheaper targets only after ``quality_gate.py`` verifies same-family
compatibility, target support, clean recovery state, non-repetitive progress,
and image parity. Among eligible targets, the router accepts the cheapest
immediate switch only when it costs less than staying after cache reads/writes
are priced by ``cost_model_v2.py``. At most one downgrade is allowed.

The gate is a conservative heuristic, not a causal quality estimator. Routed
quality remains unidentified until paired or randomized evidence is available.

Usage: python3 scripts/cache_aware_router.py export/
Writes: results/cache_aware_routes.jsonl
"""

from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
import sys

from baseline_router import route_trajectory as baseline_route_trajectory
from cost_model_v2 import (
    CostBreakdown,
    load_pricing,
    marginal_call_cost_detail,
    price_of,
    recover_prefix_calls,
    trajectory_cost_detail,
)
from load_trajectories import group_trajectories, iter_requests
from quality_gate import quality_gate


MODEL_IDS = (
    "claude-fable-5",
    "claude-opus-5",
    "claude-opus-4-8",
    "claude-opus-4-6",
    "claude-sonnet-4-6",
    "claude-sonnet-5",
    "gpt-5.6-sol",
    "gpt-5.6-terra",
    "gpt-5.6-luna",
)


@dataclass
class RouterResult:
    route: list
    evaluated_calls: int
    switch_index: object = None
    selected_target: object = None
    switch_decision: object = None
    last_rejected_decision: object = None
    quality_rejections: object = None


def _candidate_record(model, detail):
    return {
        "model": model,
        "estimated_marginal_cost_usd": detail.estimated_cost_usd,
        "estimated_cache_read_tokens": detail.estimated_cache_read_tokens,
        "estimated_cache_write_tokens": detail.estimated_cache_write_tokens,
    }


def route_calls(
    calls,
    starting_model,
    pricing=None,
    candidate_models=MODEL_IDS,
    model_support=None,
):
    """Return a deterministic quality-gated route over request prefixes.

    The starting model is locked on call zero. Starting with call one, all
    strictly cheaper candidates pass the quality gate before cost comparison.
    Ties stay. Once a switch is accepted, the model is held for the remainder.
    """
    calls = list(calls)
    if not calls:
        return RouterResult(route=[], evaluated_calls=0)

    pricing = pricing or load_pricing()
    candidates = tuple(dict.fromkeys(candidate_models))
    route = [starting_model]
    result = RouterResult(route=route, evaluated_calls=0, quality_rejections=[])

    for index in range(1, len(calls)):
        current = route[-1]
        if result.switch_index is not None:
            route.append(current)
            continue

        previous_request = calls[index - 1]
        request = calls[index]
        stay = marginal_call_cost_detail(
            request=request,
            model=current,
            previous_request=previous_request,
            previous_model=current,
            pricing=pricing,
        )
        current_price = price_of(current, pricing)[0]
        alternatives = []
        gate_records = []
        for model in candidates:
            if model == current or price_of(model, pricing)[0] >= current_price:
                continue
            gate = quality_gate(
                request=request,
                current_model=current,
                target_model=model,
                model_support=model_support,
            )
            gate_record = {"model": model, **gate.to_dict()}
            gate_records.append(gate_record)
            if not gate.allowed:
                result.quality_rejections.append({
                    "call_index": index,
                    **gate_record,
                })
                continue
            detail = marginal_call_cost_detail(
                request=request,
                model=model,
                previous_request=previous_request,
                previous_model=current,
                pricing=pricing,
            )
            alternatives.append((detail.estimated_cost_usd, model, detail))

        result.evaluated_calls += 1
        alternatives.sort(key=lambda value: (value[0], value[1]))
        decision = {
            "call_index": index,
            "current_model": current,
            "estimated_stay_cost_usd": stay.estimated_cost_usd,
            "quality_gate": gate_records,
            "candidates": [
                _candidate_record(model, detail)
                for _, model, detail in alternatives
            ],
        }

        if alternatives and alternatives[0][0] < stay.estimated_cost_usd:
            _, selected, selected_detail = alternatives[0]
            route.append(selected)
            result.switch_index = index
            result.selected_target = selected
            decision.update({
                "decision": "switch",
                "selected_model": selected,
                "estimated_switch_cost_usd": selected_detail.estimated_cost_usd,
                "estimated_immediate_saving_usd": (
                    stay.estimated_cost_usd - selected_detail.estimated_cost_usd
                ),
            })
            result.switch_decision = decision
        else:
            route.append(current)
            decision.update({
                "decision": "stay_cost" if alternatives else "stay_quality_gate",
                "selected_model": current,
                "estimated_immediate_saving_usd": 0.0,
            })
            result.last_rejected_decision = decision

    return result


def _pct_change(value, reference):
    return 0.0 if not reference else value / reference - 1.0


def baseline_model_by_request(requests):
    """Replay the starter policy, retaining its original grouping semantics."""
    result = {}
    groups = group_trajectories(requests)
    for calls in groups.values():
        route = baseline_route_trajectory(calls)
        for request, model in zip(calls, route):
            result[id(request)] = model
    return result


def main():
    export = sys.argv[1] if len(sys.argv) > 1 else "export"
    requests = [request for _, _, request in iter_requests(export)]
    pricing = load_pricing()
    baseline_models = baseline_model_by_request(requests)
    model_support = Counter(request["model"] for request in requests)

    totals = {
        "logged": CostBreakdown(),
        "baseline": CostBreakdown(),
        "routed": CostBreakdown(),
        "routed_no_cache": CostBreakdown(),
    }
    starting_models = Counter()
    selected_targets = Counter()
    recovered_calls = changed_calls = switched_rows = 0

    Path("results").mkdir(exist_ok=True)
    output_path = Path("results/cache_aware_routes.jsonl")
    with output_path.open("w", encoding="utf-8") as output:
        for line_id, request in enumerate(requests):
            calls = recover_prefix_calls(request)
            starting_model = request["model"]
            logged = [starting_model] * len(calls)
            baseline_model = baseline_models[id(request)]
            baseline = [baseline_model] * len(calls)
            routed_result = route_calls(
                calls,
                starting_model,
                pricing,
                model_support=model_support,
            )
            routed = routed_result.route

            logged_detail = trajectory_cost_detail(calls, logged, pricing)
            baseline_detail = trajectory_cost_detail(calls, baseline, pricing)
            routed_detail = trajectory_cost_detail(calls, routed, pricing)
            no_cache_detail = trajectory_cost_detail(
                calls, routed, pricing, cache_mode="none"
            )
            totals["logged"].add(logged_detail)
            totals["baseline"].add(baseline_detail)
            totals["routed"].add(routed_detail)
            totals["routed_no_cache"].add(no_cache_detail)

            starting_models[starting_model] += 1
            recovered_calls += len(calls)
            changed_calls += sum(a != b for a, b in zip(logged, routed))
            if routed_result.switch_index is not None:
                switched_rows += 1
                selected_targets[routed_result.selected_target] += 1

            output.write(json.dumps({
                "line_id": line_id,
                "starting_model": starting_model,
                "n_recovered_calls_estimated": len(calls),
                "route": routed,
                "switch_index": routed_result.switch_index,
                "selected_target": routed_result.selected_target,
                "evaluated_calls": routed_result.evaluated_calls,
                "switch_decision": routed_result.switch_decision,
                "last_rejected_decision": routed_result.last_rejected_decision,
                "quality_rejections": routed_result.quality_rejections,
                "router_policy": "cache_quality_gate_v1",
                "baseline_model": baseline_model,
                "logged_cost": logged_detail.to_dict(),
                "baseline_cost": baseline_detail.to_dict(),
                "routed_cost": routed_detail.to_dict(),
                "routed_no_cache_cost": no_cache_detail.to_dict(),
            }, ensure_ascii=False) + "\n")

    logged_cost = totals["logged"].estimated_cost_usd
    print("QUALITY-GATED CACHE-AWARE ROUTER")
    print("WARNING: quality rules are conservative heuristics, not a counterfactual quality estimate.")
    print("All token and cost values are estimates; input only, tools included, output cost excluded.")
    print(f"rows: {len(requests):,}")
    print(f"recovered model calls (estimated): {recovered_calls:,}")
    print(f"rows with one downgrade: {switched_rows:,}/{len(requests):,}")
    print(f"calls assigned a different model: {changed_calls:,}/{recovered_calls:,}")
    print(f"selected targets: {dict(selected_targets)}")
    print("\nESTIMATED INPUT COST")
    print(f"logged:                 ${logged_cost:,.4f}")
    print(f"starter baseline v2:    ${totals['baseline'].estimated_cost_usd:,.4f}  "
          f"({_pct_change(totals['baseline'].estimated_cost_usd, logged_cost):+.1%})")
    print(f"quality-gated route:    ${totals['routed'].estimated_cost_usd:,.4f}  "
          f"({_pct_change(totals['routed'].estimated_cost_usd, logged_cost):+.1%})")
    print(f"same route, no cache:   ${totals['routed_no_cache'].estimated_cost_usd:,.4f}  "
          f"({_pct_change(totals['routed_no_cache'].estimated_cost_usd, logged_cost):+.1%})")
    print("\nROUTED CACHE ACCOUNTING")
    print(f"cache-read tokens (estimated):  {totals['routed'].estimated_cache_read_tokens:,}")
    print(f"cache-write tokens (estimated): {totals['routed'].estimated_cache_write_tokens:,}")
    print(f"cache-read share (estimated):   {totals['routed'].cache_read_share:.1%}")
    print(f"cache hits/misses (estimated):  {totals['routed'].cache_hit_calls:,}/{totals['routed'].cache_miss_calls:,}")
    print(f"model switches:                 {totals['routed'].model_switches:,}")
    print(f"wrote {output_path}")


if __name__ == "__main__":
    main()
