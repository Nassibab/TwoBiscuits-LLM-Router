# TwoBiscuits-LLM-Router 🍪

> A conservative, cache-aware LLM router for reducing estimated input cost without making unsupported or risky model downgrades.

[![Python](https://img.shields.io/badge/Python-3-blue?logo=python&logoColor=white)](https://www.python.org/)
[![Tests](https://img.shields.io/badge/tests-unittest-2ea44f)](#testing)
[![Status](https://img.shields.io/badge/status-research%20prototype-orange)](#limitations)

CrumbRoute reconstructs multi-call agent trajectories from logged requests and decides whether a later call can move to a strictly cheaper model. It is intentionally conservative: routes stay within a model family, require evidence for the target model, avoid downgrades after failures or during repetitive recovery behavior, and hold an accepted route to preserve prompt-cache reuse.

## Results

On the included public-data experiment, CrumbRoute reduced estimated input cost by **6.9%**, changing 685 of 11,796 reconstructed calls across 41 of 1,000 source rows.

| Policy | Estimated input cost | Savings vs. logged |
| --- | ---: | ---: |
| Logged route | $259.35 | — |
| Starter baseline v2 | $234.25 | 9.7% |
| **CrumbRoute quality-gated policy** | **$241.47** | **6.9%** |
| Same route, no-cache sensitivity | $1,242.95 | -379.3% |

![Cost-quality scenario envelope](results/frontier.png)

> [!IMPORTANT]
> These are reproducible estimates, not production billing measurements. Tokens are approximated from serialized character counts, cache behavior is inferred from exact adjacent-prefix overlap, and output cost and latency are unavailable.

## How it works

For each reconstructed trajectory, CrumbRoute:

1. Locks the logged model for the first recovered call.
2. Considers only strictly cheaper models in the same family.
3. Rejects a downgrade when the target lacks support, the request contains an image without validated parity, the previous tool result failed, or the agent is repeating the same action role.
4. Compares the cache-aware marginal cost of switching with staying.
5. Allows at most one downgrade, then holds that model for the remaining calls.

This produces deterministic and auditable route decisions. Every output record includes the selected route, switch point, cost breakdown, candidate decisions, and quality-gate rejections.

## Quick start

### 1. Clone and install

```bash
git clone https://github.com/Nassibab/LLM-Router.git
cd LLM-Router
python3 -m pip install -r requirements.txt
```

The routing and evaluation pipeline uses the Python standard library. Pillow is required only to render `results/frontier.png`.

### 2. Prepare the dataset

Extract the challenge export into a directory such as `export/`. The loader reads every `*.jsonl` file in that directory. Each line must contain:

```json
{
  "model": "model-id",
  "input": [],
  "tools": []
}
```

The challenge dataset is not stored in this repository.

### 3. Run the router

```bash
python3 router/cache_aware_router.py /absolute/path/to/export/
```

This writes `results/cache_aware_routes.jsonl`.

### 4. Evaluate and plot

```bash
python3 router/evaluate_router.py /absolute/path/to/export/ \
  --output results/evaluation.csv

python3 router/build_provisional_frontier.py /absolute/path/to/export/ \
  --routes results/cache_aware_routes.jsonl \
  --output results/frontier.csv

python3 router/plot_frontier.py \
  results/frontier.csv results/frontier.png
```

## Testing

Run the complete test suite from the repository root:

```bash
python3 -m unittest discover -s router -p 'test_*.py' -v
```

## Project structure

```text
LLM-Router/
├── router/
│   ├── cache_aware_router.py       # Main routing policy
│   ├── quality_gate.py             # Pre-call safety and support checks
│   ├── cost_model_v2.py            # Cache-aware cost accounting
│   ├── evaluate_router.py          # Cost and support evaluation
│   ├── build_provisional_frontier.py
│   ├── plot_frontier.py
│   └── test_*.py
├── results/
│   ├── evaluation.csv
│   ├── frontier.csv
│   ├── frontier.png
│   └── routes.jsonl
├── SUBMISSION.md                    # Methodology and challenge notes
├── presentation.html                # Concise result summary
└── requirements.txt
```

## Evaluation methodology

The observed operational metric, `Y_execution`, marks a logged row as successful when no tool output reports a non-zero exit code, `success: false`, a non-empty error field, or a traceback. This measures operational cleanliness—not semantic task correctness.

Only 18 of the 41 switched rows had matched support (43.9%), below the predeclared threshold. CrumbRoute therefore leaves counterfactual routed quality and its confidence interval blank rather than presenting an unsupported estimate. See [`SUBMISSION.md`](SUBMISSION.md) for the full methodology and caveats.

## Limitations

- The experiment contains no paired counterfactual outputs from alternative models.
- Model assignment was not randomized, so routed semantic quality is not identified.
- Token usage, output cost, actual cache usage, and latency are estimated or unavailable.
- The policy is an offline research prototype, not a live inference gateway.
- Pricing and model support assumptions should be reviewed before using new data.

## Contributing

Contributions are welcome. Please open an issue before making a substantial change, keep routing decisions auditable, add tests for policy changes, and avoid claims that exceed the available evidence.

## License

No license has been published yet. Until one is added, the repository remains under standard copyright terms.

## Acknowledgements

Built for the Viktor LLM Router Challenge. Detailed submission notes and reproduction guidance are available in [`SUBMISSION.md`](SUBMISSION.md).
