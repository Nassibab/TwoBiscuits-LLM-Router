"""Off-policy evaluation.

The one thing to be precise about: the logging policy assigns ONE model per
trajectory. Under it, every non-constant route has probability exactly zero.
So IPS, per-decision IS and DR are not high-variance here - they are UNDEFINED
for any mixed route. That is a positivity violation with a zero denominator,
not something clipping fixes.

What follows from that:

* the trajectory-level contrast (whole task on m vs m') IS identified from
  pre-treatment covariates alone. Build it first - it is the only part of the
  evaluation that stands on its own, and it anchors everything else.
* call-level claims need one structural assumption, stated out loud, plus a
  reported common-support coverage fraction.
* report a BAND, not a curve. The headline number is the sensitivity parameter
  at which your advantage disappears.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from typing import Sequence

import numpy as np


# ---------------------------------------------------------------------------
# step 0 - is assignment even confounded?
# ---------------------------------------------------------------------------


def assignment_predictability(X_pre: np.ndarray, y_model: np.ndarray, n_splits: int = 5) -> dict:
    """Can the model be predicted from PRE-TREATMENT features alone?

    X_pre must be built only from the system prompt, the first user message and
    the tool definitions. Anything later leaks: style tics and tool-call
    formatting identify the family almost perfectly, and a near-1.0 AUC there
    proves nothing except that you leaked.

    AUC ~ chance  -> assignment is effectively random, plain contrasts are valid
    AUC high      -> confounded (difficulty rule, tenant or date rollout);
                     everything downstream needs propensity weighting
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.metrics import roc_auc_score

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=0)
    clf = LogisticRegression(max_iter=2000, multi_class="multinomial")
    proba = cross_val_predict(clf, X_pre, y_model, cv=cv, method="predict_proba")
    classes = np.unique(y_model)
    auc = roc_auc_score(y_model, proba, multi_class="ovr", average="macro", labels=classes)
    return {
        "macro_auc_ovr": float(auc),
        "chance": 0.5,
        "verdict": "as-if random" if auc < 0.60 else "confounded - weight it",
        "propensities": proba,
        "classes": classes.tolist(),
    }


# ---------------------------------------------------------------------------
# step 1 - the identified quantity: trajectory-level contrast
# ---------------------------------------------------------------------------


@dataclass
class Contrast:
    model_a: str
    model_b: str
    ate: float
    se: float
    n_a: int
    n_b: int
    ess: float          # effective sample size after weighting

    @property
    def ci95(self) -> tuple[float, float]:
        return (self.ate - 1.96 * self.se, self.ate + 1.96 * self.se)


def ipw_contrast(outcome: np.ndarray, model: np.ndarray, propensity: np.ndarray,
                 classes: Sequence[str], a: str, b: str,
                 trim: float = 0.01) -> Contrast:
    """Stabilised IPW contrast between two models at the TRAJECTORY level.

    Trajectory-level treatment means this is a standard observational contrast:
    no extrapolation, no cache coupling, no state selection. Report overlap and
    effective sample size alongside it - a trimmed estimate on 40 effective
    units is not the same claim as one on 400.
    """
    ia, ib = list(classes).index(a), list(classes).index(b)
    pa = np.clip(propensity[:, ia], trim, 1 - trim)
    pb = np.clip(propensity[:, ib], trim, 1 - trim)

    ma, mb = model == a, model == b
    wa = ma / pa
    wb = mb / pb
    wa = wa / wa.sum() * ma.sum() if wa.sum() else wa
    wb = wb / wb.sum() * mb.sum() if wb.sum() else wb

    mu_a = float((wa * outcome).sum() / max(wa.sum(), 1e-12))
    mu_b = float((wb * outcome).sum() / max(wb.sum(), 1e-12))

    va = float((wa * (outcome - mu_a) ** 2).sum() / max(wa.sum() ** 2, 1e-12))
    vb = float((wb * (outcome - mu_b) ** 2).sum() / max(wb.sum() ** 2, 1e-12))

    w = np.concatenate([wa[ma], wb[mb]])
    ess = float(w.sum() ** 2 / max((w ** 2).sum(), 1e-12))
    return Contrast(a, b, mu_a - mu_b, math.sqrt(va + vb), int(ma.sum()), int(mb.sum()), ess)


def tier_order(contrasts: Sequence[Contrast]) -> list[str]:
    """A partial order you MEASURED beats a total order you assumed. The brief
    asks you to infer the tier order; do not read it off the model names."""
    wins: dict[str, float] = defaultdict(float)
    for c in contrasts:
        wins[c.model_a] += c.ate
        wins[c.model_b] -= c.ate
    return [m for m, _ in sorted(wins.items(), key=lambda kv: -kv[1])]


# ---------------------------------------------------------------------------
# step 2 - the extrapolated quantity: call-level, on common support only
# ---------------------------------------------------------------------------


def common_support(sig_by_model: dict[str, set], min_models: int = 2) -> set:
    """State signatures reached by at least ``min_models`` models.

    THE number to report. Outside this set the router is guessing. States are
    caused by the treatment, so the overlap region is a biased, easy subset -
    branched-rollout work finds only 3-8% of post-fork states stay replay-valid
    after an early swap. Expect small; publish it anyway; let it decide where
    the router is allowed to act.
    """
    counts: dict = defaultdict(int)
    for sigs in sig_by_model.values():
        for s in sigs:
            counts[s] += 1
    return {s for s, n in counts.items() if n >= min_models}


def coverage(calls, support: set, state_signature) -> float:
    if not calls:
        return 0.0
    return sum(1 for c in calls if state_signature(calls, c.idx) in support) / len(calls)


# ---------------------------------------------------------------------------
# step 3 - the four checks that make it believable
# ---------------------------------------------------------------------------


def identity_placebo(estimate_fn, lats, logged_routes) -> dict:
    """Estimate the route that reproduces the log exactly. Must return zero
    change in cost and zero change in quality. Whatever drift you see is
    estimator bias - report it as the error bar on everything else."""
    d_cost, d_risk = estimate_fn(lats, logged_routes)
    return {"delta_cost": d_cost, "delta_quality": d_risk,
            "pass": abs(d_cost) < 1e-9 and abs(d_risk) < 1e-9}


def negative_control(call_level_pred: float, trajectory_level_ate: float,
                     tol: float = 0.25) -> dict:
    """Route everything to the cheapest model. The call-level estimator's
    predicted quality drop must agree with the trajectory-level contrast for
    that model, which needs no extrapolation. Agreement is the strongest
    external validation this dataset allows."""
    rel = abs(call_level_pred - trajectory_level_ate) / max(abs(trajectory_level_ate), 1e-9)
    return {"predicted": call_level_pred, "identified": trajectory_level_ate,
            "rel_error": rel, "pass": rel <= tol}


def sensitivity_band(base_risk: np.ndarray, gammas: Sequence[float],
                     evaluate) -> list[dict]:
    """Sweep Gamma: the factor by which a cheap model's TRUE failure rate on a
    matched state may exceed the observed rate.

    Publish the frontier as a band and lead with the breaking point -
    "our savings survive up to Gamma = 1.8" is a far stronger claim than any
    point estimate, and it is the 'name where it fails before the panel does'
    the brief asks for.
    """
    out = []
    for g in gammas:
        infl = np.clip(base_risk * g, 0.0, 1.0)
        res = evaluate(infl)
        out.append({"gamma": float(g), **res})
    return out


def breaking_gamma(band: Sequence[dict], key: str = "beats_baseline") -> float | None:
    for row in band:
        if not row.get(key, True):
            return row["gamma"]
    return None


def sensitivity_weights(score_fn, weight_grid: Sequence[dict], rank_fn) -> dict:
    """A frontier that survives perturbation of its own outcome weights is a
    much stronger claim than one that is optimal at a single weighting."""
    orders = [tuple(rank_fn(score_fn(w))) for w in weight_grid]
    return {"n_grid": len(weight_grid), "stable": len(set(orders)) == 1,
            "distinct_orderings": len(set(orders))}
