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

## Four understandable heuristic rules

These are the most useful rules we found for making a conservative routing decision. They are auditable safety rules, not proof that the switched model will achieve the same task quality.

| Rule | Plain-language meaning |
|---|---|
| Evidence gate | Do not switch to a model unless it appears in at least 50 logged examples; we avoid trusting a model we have barely seen. |
| Image guard | Do not switch when the request contains an image because we do not have enough evidence that the cheaper model handles images equally well. |
| Recovery and repetition guard | Stay with the current model after a tool error or when the agent repeats the same kind of action four times; these are signs that the task is already struggling. |
| Same-family, one-switch rule | Only move between models from the same family, keep the logged model for the first call, and switch at most once; this avoids tool incompatibility and repeated cache loss. |

After these rules pass, a switch is made only when the cache-aware estimated cost of switching is lower than staying. The chosen model is then held for the rest of the trajectory.

### Cache-related heuristics in the heuristic router

| What the router does | Why it does this |
|---|---|
| Begin with the original model | The original model has already read the task history. Starting with another model would mean paying for that history again. |
| Change models no more than once | Every change can lose the cost benefit of remembered context. Several changes usually cost more than they save. |
| Change only when the total next-call cost is lower | A model with a cheaper listed price may still be expensive if it must read the whole task history again. The router includes that extra cost before deciding. |
| Keep using the new model after a change | The new model gradually builds up its own remembered context. Changing again would throw away that benefit. |
| Charge repeated and new text differently | Text the same model has already seen is cheaper to process than new text. The router estimates these two parts separately. |

## Signals used to train the classifier

Every input signal describes only what was known **before** the next model action. The classifier never sees the current action or its result when predicting its risk.

| Training signal | Plain-language meaning |
|---|---|
| Step depth | How far the agent has progressed through the task. |
| Prefix size | How much conversation and tool history the model must read so far. |
| After an error | Whether the most recent tool call failed. |
| Action uncertainty | How unpredictable the next kind of action has historically been in a similar situation. |
| Available tools | How many tools the model can choose from. |
| Prior tool calls | How many tool calls the agent has already made. |
| Prior error rate | What fraction of earlier tool calls in this task failed. |
| Reasoning share | How much of the previous trajectory was reasoning rather than acting or messaging. |
| Cached share | How much of the current input can probably be read from cache. |
| Steps since error | How long the agent has progressed without another failure. |
| Prior timeouts | How many earlier tool calls timed out. |
| Prior empty results | How many earlier tools returned nothing useful. |
| Prior truncated results | How many earlier tool outputs were cut short because they were too large. |
| Repetition streak | How many consecutive recent actions used the same kind of tool. |
| Previous output size | Roughly how large the preceding model output was. |
| Distinct tool roles | How many different kinds of work—such as reading, editing or running commands—the agent has used. |
| Irreversible tool available | Whether the task offers a tool that can change files, run commands, send messages or submit work. |
| Previous tool role | The category of the last action: shell, edit, read, image, wait, messaging, transfer, submit, UI, other or none. Raw tool names are deliberately removed so they do not reveal the model family. |

The training target is a **composite failure label**: a step is marked as failed when the environment reports a structured error (for example, a non-zero exit code, timeout, `success: false`, error field or traceback), or when the trace indicates that a tool result was ignored or the model fabricated unsupported output. This target measures operational trace quality, not full semantic task success.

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
