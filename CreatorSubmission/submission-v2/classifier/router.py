"""The router: an exact Viterbi pass over a T x M lattice.

The cache penalty depends only on whether this call's model equals the previous
call's, so total route cost decomposes into per-call terms plus pairwise
transition terms. That is a chain, and chains are solved exactly by dynamic
programming - not by per-call independent argmax, which cannot see the switch
penalty at all.

    minimise over r:  sum_i [ cost_i(m_i | m_{i-1}) + lam * risk_i(m_i) ]

Sweeping ``lam`` from 0 to infinity traces the whole cost-quality frontier, one
DP pass per point. One hyperparameter, and it is the axis of the headline chart.

Hard constraint: never downgrade a call that can take an irreversible external
action. A pure cost objective will happily route the one call that posts to a
human channel to the weakest model available.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Sequence

from costing import CallTokens, RESET_ON_SWITCH, call_cost

# Tools whose invocation has side effects outside the agent. A call that is
# likely to emit one of these gets a capability floor. Extend once the real
# toolset is visible.
IRREVERSIBLE_TOOLS = {
    "bash", "send_message", "post_message", "send_email", "create_payment",
    "write_file", "delete_file", "run_command", "reply_in_thread",
}


@dataclass
class Lattice:
    """One trajectory, ready to route."""

    toks: list[CallTokens]
    models: list[str]
    risk: list[list[float]]        # risk[i][m] in [0, 1]: P(this call goes wrong)
    allowed: list[list[bool]]      # capability floor / hard constraints

    @property
    def T(self) -> int:
        return len(self.toks)


def viterbi(lat: Lattice, lam: float, *, regime: str = RESET_ON_SWITCH) -> tuple[list[str], float, float]:
    """Return (route, cost_usd, total_risk) minimising cost + lam * risk."""
    T, M = lat.T, len(lat.models)
    if T == 0:
        return [], 0.0, 0.0

    INF = math.inf
    # dp[m] = best objective for a prefix ending on model m
    dp = [INF] * M
    back: list[list[int]] = [[-1] * M for _ in range(T)]

    for m in range(M):
        if not lat.allowed[0][m]:
            continue
        c = call_cost(lat.toks[0], lat.models[m], None, regime=regime)
        dp[m] = c + lam * lat.risk[0][m]

    for i in range(1, T):
        nxt = [INF] * M
        for m in range(M):
            if not lat.allowed[i][m]:
                continue
            r = lam * lat.risk[i][m]
            best, arg = INF, -1
            for p in range(M):
                if dp[p] == INF:
                    continue
                c = call_cost(lat.toks[i], lat.models[m], lat.models[p], regime=regime)
                v = dp[p] + c + r
                if v < best:
                    best, arg = v, p
            nxt[m], back[i][m] = best, arg
        dp = nxt

    end = min(range(M), key=lambda m: dp[m])
    if dp[end] == INF:
        raise ValueError("no feasible route - constraints are contradictory")

    idxs = [end]
    for i in range(T - 1, 0, -1):
        idxs.append(back[i][idxs[-1]])
    idxs.reverse()

    route = [lat.models[m] for m in idxs]
    cost = 0.0
    prev = None
    for i, m in enumerate(idxs):
        cost += call_cost(lat.toks[i], lat.models[m], prev, regime=regime)
        prev = lat.models[m]
    risk = sum(lat.risk[i][m] for i, m in enumerate(idxs))
    return route, cost, risk


def frontier(lats: Sequence[Lattice], lams: Sequence[float] | None = None,
             *, regime: str = RESET_ON_SWITCH) -> list[dict]:
    """One (cost, risk) point per lambda, aggregated over trajectories."""
    if lams is None:
        lams = [0.0] + [10 ** e for e in range(-6, 3)] + [math.inf]
    out = []
    for lam in lams:
        cost = risk = 0.0
        switches = 0
        for lat in lats:
            r, c, k = viterbi(lat, lam if lam != math.inf else 1e12, regime=regime)
            cost += c
            risk += k
            switches += sum(1 for a, b in zip(r, r[1:]) if a != b)
        out.append({"lambda": lam, "cost": cost, "risk": risk, "switches": switches})
    return out


# ---------------------------------------------------------------------------
# baselines - all must run through the same harness as the router
# ---------------------------------------------------------------------------


def fixed_route(lat: Lattice, model: str, *, regime: str = RESET_ON_SWITCH) -> tuple[float, float]:
    m = lat.models.index(model)
    cost = 0.0
    prev = None
    for i in range(lat.T):
        cost += call_cost(lat.toks[i], model, prev, regime=regime)
        prev = model
    return cost, sum(lat.risk[i][m] for i in range(lat.T))


def greedy_route(lat: Lattice, lam: float, *, regime: str = RESET_ON_SWITCH) -> tuple[float, float]:
    """Per-call argmax, cache-blind at the transition. Exists to be beaten:
    the gap between this and ``viterbi`` is the value of modelling the switch."""
    cost = risk = 0.0
    prev = None
    for i in range(lat.T):
        best, arg = math.inf, None
        for m, name in enumerate(lat.models):
            if not lat.allowed[i][m]:
                continue
            v = call_cost(lat.toks[i], name, prev, regime=regime) + lam * lat.risk[i][m]
            if v < best:
                best, arg = v, m
        cost += call_cost(lat.toks[i], lat.models[arg], prev, regime=regime)
        risk += lat.risk[i][arg]
        prev = lat.models[arg]
    return cost, risk


# ---------------------------------------------------------------------------
# constraints
# ---------------------------------------------------------------------------


def capability_floor(
    calls, models: Sequence[str], tier_rank: dict[str, int], min_rank: int,
    predict_irreversible: Callable[[object], bool] | None = None,
) -> list[list[bool]]:
    """``allowed[i][m]``: False where call i may act irreversibly and model m
    sits below ``min_rank``. ``tier_rank`` is the order you *derived*, not the
    one you read off the model names."""
    pred = predict_irreversible or _looks_irreversible
    out = []
    for c in calls:
        risky = pred(c)
        out.append([not risky or tier_rank.get(m, 0) >= min_rank for m in models])
    return out


def _looks_irreversible(call) -> bool:
    """Weak default: the call has a side-effecting tool available and the
    conversation has already used one. Replace with the next-action classifier
    - this must be predictable from the prefix, never read off the outcome."""
    names = {t.get("name") for t in call.tools if isinstance(t, dict)}
    if not (names & IRREVERSIBLE_TOOLS):
        return False
    for it in call.input:
        if isinstance(it, dict) and it.get("type") == "function_call":
            if it.get("name") in IRREVERSIBLE_TOOLS:
                return True
    return False
