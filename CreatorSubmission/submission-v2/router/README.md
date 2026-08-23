# Router entry point

This submission contains two intentionally separate router implementations:

- `../heuristic/`: the conservative primary result. It uses explicit family, support, image, error and repetition gates and permits at most one switch.
- `../classifier/`: the experimental learned result. It estimates per-step failure risk and solves a cache-aware, same-family, at-most-one-switch route.

The exact clean-environment reproduction commands and the honest interpretation of both results are in `../SUBMISSION.md`.
