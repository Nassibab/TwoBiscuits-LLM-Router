# Creator — classifier + heuristic router submission

**Objective:** Reduce cache-aware model cost while constraining predicted or heuristic quality risk.

**Routing signal:** Reconstructed within-request steps, prefix-only state features, observed tool failures, silent-failure indicators, model-family support, and cache-aware token cost.

**Headline result (held-out 02, cache-aware):** The conservative heuristic estimates **4.74% lower cost** across 36 switched rows; routed quality is unidentified because matched support is insufficient. The experimental classifier estimates **48.40% lower cost**, but this is a counterfactual prediction rather than a measured quality-preserving result.

**Off-policy method:** Classifier with grouped cross-fitting, calibration and inverse-propensity weighting; heuristic with matched-support auditing. **Weakest point:** only the logged model outcome is observed, so neither method directly identifies quality after a model switch.

## Team members

| Name | Email | Role |
|---|---|---|
| Rishav Ghosh | rishavghosh605@gmail.com | Teamspace owner |
| Nassib Aboud | nassib.aboud@hm.edu | Teamspace member |
| Om Anant Kulkarni | om.kulkarni@tum.de | Teamspace member |
| Yuchao Xie | yuchaodeboer@icloud.com | Teamspace member |

This package deliberately includes both approaches in separate folders:

- `classifier/` learns a per-step failure-risk model, then chooses a same-family route with at most one switch.
- `heuristic/` uses explicit safety rules (same family, support, error/repetition and image guards) before allowing one cheaper switch.

## Honest result

The frozen classifier reports a large *estimated* opportunity, but it is not a measured quality win. It was trained only on public set 01, selected lambda `0.0` on that set, and then applied unchanged to held-out set 02.

| Router / split | Estimated cost saving | Changed rows | Quality evidence |
|---|---:|---:|---|
| Classifier / public 01 | 48.79% | 574 | predicted failures -52.98; counterfactual only |
| Classifier / held-out 02 | 48.40% | 591 | predicted failures -74.04; counterfactual only |
| Heuristic / public 01 | 6.89% | 41 | routed quality unidentified; support insufficient |
| Heuristic / held-out 02 | 4.74% | 36 | routed quality unidentified; support insufficient |

The classifier generalizes reasonably on the *logged* held-out route (Brier 0.0864, ECE 0.0159), but that only checks prediction for the model that actually ran. It does not validate what would happen after switching. The 48% number should therefore be presented as an aggressive hypothesis for an A/B experiment, not a proven saving. The heuristic is more conservative and easier to defend, but also lacks direct routed outcomes.

## Reproduce

From the extracted `submission/` directory, create an environment and install the classifier dependencies:

```bash
python3 -m venv .venv
.venv/bin/pip install -r classifier/requirements.txt
.venv/bin/python classifier/run_submission.py /absolute/path/to/public01 /absolute/path/to/heldout02 --output-root results/classifier --model models/classifier.joblib
```

This fits public 01, freezes `models/classifier.joblib`, selects the public-data lambda under the predicted non-degradation rule, and loads—not refits—the classifier for held-out 02.

Reproduce the heuristic public and held-out headline artifacts from the package root. The router writes its route to `results/cache_aware_routes.jsonl`; each evaluation command writes to the split-specific directory:

```bash
python heuristic/test_quality_gate.py
python heuristic/test_cache_aware_router.py
python heuristic/test_evaluate_router.py
python heuristic/cache_aware_router.py /absolute/path/to/public01
python heuristic/evaluate_router.py /absolute/path/to/public01 results/cache_aware_routes.jsonl --output results/heuristic/public/evaluation.csv
python heuristic/cache_aware_router.py /absolute/path/to/heldout02
python heuristic/evaluate_router.py /absolute/path/to/heldout02 results/cache_aware_routes.jsonl --output results/heuristic/heldout/evaluation.csv
```

## Contents

- `classifier/` — learned risk model, cache-aware one-switch router, experiment runner, and focused regression tests.
- `heuristic/` — rule-based quality gate, router, evaluator, and tests.
- `router/` — submission entry point describing both routing implementations and their exact commands.
- `models/classifier.joblib` — classifier frozen after public-data training; contains no raw prompts.
- `results/classifier/{public,heldout}/` — learned-router routes and metrics.
- `results/heuristic/{public,heldout}/` — conservative-router routes, evaluation, and frontier.
- `presentation.html` — concise, self-contained summary for reviewers.

Raw challenge data and the local virtual environment are intentionally excluded.
