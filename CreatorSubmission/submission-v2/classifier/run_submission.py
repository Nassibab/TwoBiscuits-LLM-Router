#!/usr/bin/env python3
"""Train once on public data, freeze, route public and held-out exports."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from pipeline import ModelRouter
from riskmodel import brier, ece


LAMBDAS = (0.0, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0,
           10.0, 30.0, 100.0, 300.0, 1000.0)


def logged_metrics(router: ModelRouter) -> dict:
    baseline = router.baselines()[0]
    predictions = np.empty(len(router.ds), dtype=float)
    for lat, line_id in zip(router.lats, router.line_ids):
        rows = np.flatnonzero(router.ds.groups == line_id)
        source = router.ds.model[rows[0]]
        head = router.models.index(source)
        predictions[rows] = [lat.risk[i][head] for i in range(lat.T)]
    return {
        "rows": len(router.calls),
        "steps": len(router.ds),
        "observed_failures": int(router.ds.y.sum()),
        "observed_failure_rate": float(router.ds.y.mean()),
        "predicted_logged_failures": baseline.risk,
        "logged_cost_usd": baseline.cost,
        "logged_brier": brier(predictions, router.ds.y),
        "logged_ece": ece(predictions, router.ds.y),
        "logged_auc": float(roc_auc_score(router.ds.y, predictions)),
    }


def tune(router: ModelRouter) -> tuple[float, list[dict]]:
    baseline = router.baselines()[0]
    frontier = []
    for lam in LAMBDAS:
        point = router.route(lam, policy="1switch")
        frontier.append({key: value for key, value in point.items() if key != "routes"})
    feasible = [point for point in frontier
                if point["expected_failures"] <= baseline.risk + 1e-9]
    chosen = min(feasible, key=lambda point: (point["cost"], point["expected_failures"]))
    return float(chosen["lam"]), frontier


def sweep(router: ModelRouter) -> list[dict]:
    """Evaluate the already-frozen policy over the declared lambda grid."""
    return [
        {key: value for key, value in router.route(lam, policy="1switch").items()
         if key != "routes"}
        for lam in LAMBDAS
    ]


def write_routes(router: ModelRouter, lam: float, path: Path) -> dict:
    result = router.route(lam, policy="1switch")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as output:
        for lat, line_id, route in zip(router.lats, router.line_ids, result["routes"]):
            source = router.ds.model[np.flatnonzero(router.ds.groups == line_id)[0]]
            switch = next((i for i, model in enumerate(route) if model != source), None)
            output.write(json.dumps({
                "line_id": line_id,
                "starting_model": source,
                "n_recovered_steps": lat.T,
                "route": route,
                "switch_index": switch,
                "selected_target": route[switch] if switch is not None else None,
                "router_policy": "frozen_classifier_same_family_1switch_v1",
                "lambda": lam,
            }, ensure_ascii=False) + "\n")
    return {key: value for key, value in result.items() if key != "routes"}


def write_result(router: ModelRouter, lam: float, output_dir: Path,
                 frontier: list[dict] | None = None) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics = logged_metrics(router)
    metrics["route"] = write_routes(router, lam, output_dir / "routes.jsonl")
    metrics["route"]["saving_vs_logged"] = (
        1.0 - metrics["route"]["cost"] / metrics["logged_cost_usd"]
    )
    metrics["route"]["predicted_failure_delta_vs_logged"] = (
        metrics["route"]["expected_failures"] - metrics["predicted_logged_failures"]
    )
    (output_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
    )
    if frontier is not None:
        with (output_dir / "frontier.csv").open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(frontier[0]))
            writer.writeheader()
            writer.writerows(frontier)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("public_export")
    parser.add_argument("heldout_export")
    parser.add_argument("--output-root", default="../results/classifier")
    parser.add_argument("--model", default="../models/classifier.joblib")
    args = parser.parse_args()

    model_path = Path(args.model)
    public = ModelRouter(args.public_export).fit()
    lam, frontier = tune(public)
    public.save(model_path)
    public_metrics = write_result(public, lam, Path(args.output_root) / "public", frontier)

    # This is deliberately load+transform, never fit: validation cannot alter
    # the classifier, support gate, or selected public-data lambda.
    heldout = ModelRouter.load(model_path, args.heldout_export)
    heldout_metrics = write_result(
        heldout, lam, Path(args.output_root) / "heldout", sweep(heldout)
    )
    manifest = {
        "selected_lambda": lam,
        "selection_rule": "minimum public predicted cost with no predicted quality degradation",
        "public": public_metrics,
        "heldout": heldout_metrics,
    }
    root = Path(args.output_root)
    (root / "experiment.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
