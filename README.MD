# The Two Biscuits — Viktor Challenge submission

A conservative, cache-aware model router that estimates input-cost savings
while refusing unsupported or risky model downgrades.

See [SUBMISSION.md](SUBMISSION.md) for the methodology, results, limitations,
and complete reproduction commands.

## Quick verification

```bash
python3 -m pip install -r requirements.txt
python3 -m unittest discover -s router -p 'test_*.py' -v
python3 router/cost_model_v2.py --self-test
python3 router/plot_frontier.py results/frontier.csv results/frontier.png
```

The end-to-end evaluation commands require the challenge JSONL export, which
is intentionally kept outside this repository. See `SUBMISSION.md` for usage.
