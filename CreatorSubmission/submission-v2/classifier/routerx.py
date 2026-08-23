"""Router v2 — built on what the analysis actually established.

Four findings drove the design:

1. CACHE ECONOMICS DOMINATE. A switch costs 4.5-4.7x a warm call at the cached
   shares we measured (79-99%). Every optimal route found by the unconstrained
   DP was constant. Block structure is not an assumption here, it is a measured
   outcome.

2. FAILURE IS MOSTLY NOT STATE-DETERMINED. The ceiling experiment: prefix-only
   AUC 0.738, and giving the model the exact action it is scoring lifts it only
   to 0.779. Per-step routing has little to work with, which is why the honest
   policy class is "one model per task, with at most one downgrade".

3. CROSS-FAMILY COMPARISON IS CONFOUNDED. The toolset identifies the family
   perfectly (bash/file_edit vs shell_command/apply_patch), so a router that
   moves work across families is claiming credit it cannot defend. Hence the
   `family` restriction.

4. LAGRANGIAN SWEEPING ONLY REACHES THE CONVEX HULL. Non-convex parts of the
   true Pareto front are unreachable by any lambda. The budget-constrained DP
   reaches them.

Metrics follow the routing-benchmark literature: AIQ and the non-decreasing
convex hull with zero/oracle routers from RouterBench (arXiv:2403.12031),
CPT(x%) from RouteLLM (arXiv:2406.18665), and failure-aware CostSave plus
TrajPass from TwinRouterBench (arXiv:2605.18859).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

from costing import RESET_ON_SWITCH, call_cost
from router import Lattice  # noqa: F401  (re-exported for convenience)

INF = math.inf


# ---------------------------------------------------------------------------
# 1. budget-constrained DP  -  reaches the non-convex Pareto points
# ---------------------------------------------------------------------------


def viterbi_budget(lat: Lattice, lam: float, max_switches: int,
                   *, regime: str = RESET_ON_SWITCH):
    """Exact route minimising cost + lam*risk subject to <= max_switches.

    State is (model, switches used). O(T * M^2 * B). Sweeping the BUDGET at
    fixed lambda traces points a lambda-sweep cannot reach, because the
    Lagrangian only ever recovers the lower convex hull of the achievable set.
    """
    T, M = lat.T, len(lat.models)
    B = max_switches + 1
    if T == 0:
        return [], 0.0, 0.0

    dp = [[INF] * B for _ in range(M)]
    back = [[[(-1, -1)] * B for _ in range(M)] for _ in range(T)]

    for m in range(M):
        if lat.allowed[0][m]:
            dp[m][0] = call_cost(lat.toks[0], lat.models[m], None,
                                 regime=regime) + lam * lat.risk[0][m]

    for i in range(1, T):
        nxt = [[INF] * B for _ in range(M)]
        for m in range(M):
            if not lat.allowed[i][m]:
                continue
            r = lam * lat.risk[i][m]
            for p in range(M):
                sw = int(p != m)
                c = call_cost(lat.toks[i], lat.models[m], lat.models[p],
                              regime=regime)
                for b in range(B):
                    if dp[p][b] == INF:
                        continue
                    nb = b + sw
                    if nb >= B:
                        continue
                    v = dp[p][b] + c + r
                    if v < nxt[m][nb]:
                        nxt[m][nb] = v
                        back[i][m][nb] = (p, b)
        dp = nxt

    best, arg = INF, None
    for m in range(M):
        for b in range(B):
            if dp[m][b] < best:
                best, arg = dp[m][b], (m, b)
    if arg is None:
        raise ValueError("no feasible route under the capability floor")

    idxs = [arg[0]]
    m, b = arg
    for i in range(T - 1, 0, -1):
        m, b = back[i][m][b]
        idxs.append(m)
    idxs.reverse()

    route = [lat.models[k] for k in idxs]
    cost, prev = 0.0, None
    for i, k in enumerate(idxs):
        cost += call_cost(lat.toks[i], lat.models[k], prev, regime=regime)
        prev = lat.models[k]
    risk = sum(lat.risk[i][k] for i, k in enumerate(idxs))
    return route, cost, risk


# ---------------------------------------------------------------------------
# 2. optimal stopping  -  the policy class the economics actually permit
# ---------------------------------------------------------------------------


def single_switch(lat: Lattice, lam: float, *, regime: str = RESET_ON_SWITCH):
    """Best route of the form: model A for steps [0,tau), model B thereafter.

    Because a round trip needs ~9-27 consecutive cheap calls to amortise at the
    official rates, and the median trajectory is 10 steps, the reachable policy
    class collapses to "choose once, optionally downgrade once, never return".
    Choosing tau is then an optimal-stopping problem, solved here by
    enumeration in O(T * M^2) - exact, and with one interpretable parameter.
    """
    T, M = lat.T, len(lat.models)
    if T == 0:
        return [], 0.0, 0.0
    best = (INF, None)
    for a in range(M):
        for b in range(M):
            for tau in range(1, T + 1):
                idxs = [a] * tau + [b] * (T - tau)
                if any(not lat.allowed[i][k] for i, k in enumerate(idxs)):
                    continue
                cost, prev, risk = 0.0, None, 0.0
                for i, k in enumerate(idxs):
                    cost += call_cost(lat.toks[i], lat.models[k], prev, regime=regime)
                    risk += lat.risk[i][k]
                    prev = lat.models[k]
                obj = cost + lam * risk
                if obj < best[0]:
                    best = (obj, (idxs, cost, risk))
    _, (idxs, cost, risk) = best
    return [lat.models[k] for k in idxs], cost, risk


def oracle_route(lat: Lattice, *, regime: str = RESET_ON_SWITCH):
    """Cheapest route among those achieving the MINIMUM achievable risk.

    Upper bound on quality with perfect foresight. RouterBench reports oracle
    routing at 2-5x cost savings over the best single model; the gap between
    your router and this line is the fraction of the prize you captured.
    """
    T = lat.T
    idxs = [min(range(len(lat.models)),
                key=lambda m: (lat.risk[i][m] if lat.allowed[i][m] else INF))
            for i in range(T)]
    cost, prev = 0.0, None
    for i, k in enumerate(idxs):
        cost += call_cost(lat.toks[i], lat.models[k], prev, regime=regime)
        prev = lat.models[k]
    return ([lat.models[k] for k in idxs], cost,
            sum(lat.risk[i][k] for i, k in enumerate(idxs)))


# ---------------------------------------------------------------------------
# 3. constraints
# ---------------------------------------------------------------------------


def capability_floor(step_roles: Sequence[str], models: Sequence[str],
                     rank: dict[str, int], min_rank: int,
                     irreversible: set) -> list[list[bool]]:
    """Forbid downgrading a step whose PREVIOUS role was irreversible.

    Note the deliberate weakness: the router cannot know what this step will
    do, only what the last one did. That is the honest constraint - anything
    stronger would need the action, which is exactly what we are routing.
    """
    return [[(role not in irreversible) or rank.get(m, 0) >= min_rank
             for m in models] for role in step_roles]


def family_restriction(models: Sequence[str], family: str) -> list[bool]:
    """Restrict the action set to one model family.

    The toolset identifies the family perfectly, so a cross-family route mixes
    a treatment effect with a toolset effect that no adjustment can separate.
    Reporting a within-family frontier alongside the unrestricted one is the
    honest way to present both.
    """
    def fam(m):
        return "gpt" if m.startswith("gpt") else "claude"
    return [fam(m) == family for m in models]


# ---------------------------------------------------------------------------
# 4. frontier construction and benchmark metrics
# ---------------------------------------------------------------------------


@dataclass
class Point:
    cost: float
    risk: float          # expected failures (lower is better)
    label: str
    switches: int = 0

    @property
    def quality(self) -> float:
        return -self.risk


def pareto(points: Sequence[Point]) -> list[Point]:
    """Non-dominated set: nothing cheaper AND safer exists."""
    out = []
    for p in points:
        if not any(q.cost <= p.cost and q.risk <= p.risk and
                   (q.cost < p.cost or q.risk < p.risk) for q in points):
            out.append(p)
    return sorted(out, key=lambda p: p.cost)


def nondecreasing_hull(points: Sequence[Point]) -> list[Point]:
    """RouterBench's construction: spending more must never buy less quality.
    Points below the running best are dominated and must not be plotted as if
    they compete."""
    out, best = [], INF
    for p in sorted(points, key=lambda p: p.cost):
        if p.risk < best:
            best = p.risk
            out.append(p)
    return out


def aiq(points: Sequence[Point], risk_max: float) -> float:
    """Average Improvement in Quality — normalised area under the cost-quality
    curve over the observed cost range (RouterBench). Higher is better."""
    hull = nondecreasing_hull(points)
    if len(hull) < 2:
        return 0.0
    lo, hi = hull[0].cost, hull[-1].cost
    if hi <= lo:
        return 0.0
    area = 0.0
    for a, b in zip(hull, hull[1:]):
        q_a, q_b = 1 - a.risk / risk_max, 1 - b.risk / risk_max
        area += 0.5 * (q_a + q_b) * (b.cost - a.cost)
    return area / (hi - lo)


def cpt(points: Sequence[Point], weak_risk: float, strong_risk: float,
        frac: float) -> float | None:
    """Call-Performance Threshold (RouteLLM): the lowest cost at which the
    router recovers `frac` of the weak-to-strong quality gap. Returns None if
    the router never reaches it."""
    gap = weak_risk - strong_risk
    if gap <= 0:
        return None
    target = weak_risk - frac * gap
    ok = [p for p in points if p.risk <= target]
    return min(p.cost for p in ok) if ok else None


def cost_save(router_cost: float, baseline_cost: float,
              router_fail: float, baseline_fail: float,
              penalty_per_failure: float) -> float:
    """Failure-aware CostSave (TwinRouterBench): savings net of the cost of the
    extra failures the router causes. Without the penalty term, "savings" are
    trivially maximised by degrading."""
    return ((baseline_cost - router_cost)
            - penalty_per_failure * (router_fail - baseline_fail))


def cost_per_success(cost: float, expected_failures: float,
                     n_steps: int) -> float:
    """Cost divided by the expected number of steps that did NOT fail. The only
    cost metric that prices "cheap but breaks"."""
    ok = max(n_steps - expected_failures, 1e-9)
    return cost / ok


# ---------------------------------------------------------------------------
# 5. honesty checks
# ---------------------------------------------------------------------------


def identity_placebo(lats: Sequence[Lattice], logged: Sequence[Sequence[str]],
                     observed_failures: float, *, regime: str = RESET_ON_SWITCH):
    """Score the route that reproduces the log exactly.

    Cost must match the logged cost to machine precision (it is the same
    arithmetic). Predicted failures must land near the OBSERVED count - that is
    the only external check available on the counterfactual columns, and any
    drift is estimator bias that belongs as an error bar on every other number.
    """
    cost = risk = 0.0
    for lat, route in zip(lats, logged):
        prev = None
        for i, m in enumerate(route):
            cost += call_cost(lat.toks[i], m, prev, regime=regime)
            prev = m
            risk += lat.risk[i][lat.models.index(m)]
    return {"cost": cost, "predicted_failures": risk,
            "observed_failures": observed_failures,
            "relative_error": (risk - observed_failures) / max(observed_failures, 1e-9)}


def gamma_sweep(lats: Sequence[Lattice], solve, gammas: Sequence[float],
                baseline_cost: float, baseline_risk: float, **kw):
    """Inflate every counterfactual risk by Gamma and re-solve.

    Gamma is the factor by which a model's TRUE failure rate at a matched state
    may exceed what we estimated. The reported number is the Gamma at which the
    router stops dominating the baseline — a far stronger claim than any point
    estimate, and the 'name where it fails before the panel does' the brief asks
    for.
    """
    out = []
    for g in gammas:
        infl = []
        for lat in lats:
            infl.append(Lattice(lat.toks, lat.models,
                                [[min(1.0, r * g) for r in row] for row in lat.risk],
                                lat.allowed))
        cost = risk = 0.0
        for lat in infl:
            _, c, k = solve(lat, **kw)
            cost += c
            risk += k
        out.append({"gamma": float(g), "cost": cost, "risk": risk,
                    "dominates": cost <= baseline_cost and risk <= baseline_risk})
    return out


def breaking_gamma(sweep: Sequence[dict]) -> float | None:
    for row in sweep:
        if not row["dominates"]:
            return row["gamma"]
    return None
