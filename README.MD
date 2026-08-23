# CrumbRoute 🍪

A conservative, cache-aware LLM router that cuts estimated input cost without
making unsupported or risky model downgrades.

CrumbRoute stays within model families, protects recovery and image-heavy
requests, and avoids cache-breaking route changes.

```bash
python3 -m pip install -r requirements.txt
python3 -m unittest discover -s router -p 'test_*.py' -v
```

See [SUBMISSION.md](SUBMISSION.md) for results, methodology, and reproduction.
