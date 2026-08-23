"""The bridge: trajectory-level signal -> per-call risk -> lattice.

``signals.py`` produces ONE score per trajectory. ``router.py`` wants
``risk[i][m]`` - per call, per model. Exactly one hard inference step sits in
that gap, and it is the crux of the whole submission: credit assignment.

Three signal channels enter the pipeline at different points and must never be
confused with each other:

    phi(s_i)  decision-time features, prefix-only        -> ROUTER INPUT
    y_i       realised per-call failure, post-hoc        -> TRAINING LABEL
    Y         trajectory outcome                         -> VALIDATION TARGET

phi never sees y. y is never a router feature. Y is what makes y credible.
Two checks close the loop, and if either fails the router is routing on noise:

    predictability : does phi(s) predict y_i above base rate?
    aggregation    : does the per-call label aggregate to predict Y?

One consistency requirement that is easy to violate and fatal if you do: the
phi the router routes on must be the SAME phi the OPE matcher conditions on.
Route on a feature the matcher ignores and your estimate does not describe your
router. ``assert_consistent_features`` exists to catch that.
"""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np

from costing import CallTokens
from router import Lattice
from signals import ERROR_PAT, state_signature

# ---------------------------------------------------------------------------
# 1. per-call labels: attribute failure to the call that CAUSED it
# ---------------------------------------------------------------------------


@dataclass
class CallLabel:
    idx: int
    local_failure: int      # this call emitted something that broke
    recovery_calls: int     # consecutive following calls still cleaning it up
    y: float                # composite label used for training

    @staticmethod
    def compose(local: int, recovery: int, decay: float = 0.5) -> float:
        """A call's risk is its own break plus the damage it caused downstream.

        Recovery length is OBSERVABLE from the trace - it is the number of calls
        before the trajectory gets back on a clean footing - so this is not an
        assumption, it is a measurement.
        """
        return min(1.0, local + decay * min(recovery, 4) / 4.0)


def local_failures(calls, trajs, decay: float = 0.5) -> dict[int, CallLabel]:
    """Attribute each break to the emitting call, not to where it surfaced.

    A malformed argument shows up as a tool error one item later; the call that
    wrote the argument owns it. Getting this attribution wrong systematically
    blames the recovery call - which is the one that most needed capability -
    and your router will learn to downgrade exactly the wrong calls.
    """
    raw: dict[int, int] = {}
    for c in calls:
        emitted = c.output_items(calls)
        if emitted is None:
            raw[c.idx] = 0
            continue
        declared = {t.get("name") for t in c.tools if isinstance(t, dict)}
        bad = 0
        for it in emitted:
            if it.get("type") != "function_call":
                continue
            if it.get("name") not in declared:
                bad = 1
            args = it.get("arguments", "")
            if isinstance(args, str) and args.strip():
                try:
                    json.loads(args)
                except json.JSONDecodeError:
                    bad = 1
        for it in c.env_items(calls):          # the environment's verdict on it
            out = it.get("output", "")
            if isinstance(out, str) and ERROR_PAT.search(out[:2000]):
                bad = 1
        raw[c.idx] = bad

    out: dict[int, CallLabel] = {}
    for t in trajs:
        seq = t.call_idxs
        for pos, ci in enumerate(seq):
            rec = 0
            for nxt in seq[pos + 1:]:
                if raw.get(nxt, 0) == 0:
                    break
                rec += 1
            out[ci] = CallLabel(ci, raw[ci], rec, CallLabel.compose(raw[ci], rec, decay))
    return out


# ---------------------------------------------------------------------------
# 2. decision-time features - the leakage boundary is absolute
# ---------------------------------------------------------------------------


def phi(calls, ci: int, entropy: dict[tuple, float] | None = None) -> dict[str, float]:
    """Features computable BEFORE the call runs. Nothing here may depend on
    what the model emitted, or on which model served it."""
    c = calls[ci]
    sig = state_signature(calls, ci)
    n_items = len(c.input)
    last_err = float(sig[1])
    return {
        "position": float(c.position),
        "log_items": float(np.log1p(n_items)),
        "n_tools": float(len(c.tools)),
        "after_error": last_err,
        "depth_bucket": float(sig[2]),
        "has_tool_history": float(any(
            isinstance(i, dict) and i.get("type") == "function_call" for i in c.input)),
        "action_entropy": float((entropy or {}).get(sig, 0.0)),
    }


FEATURE_ORDER = ["position", "log_items", "n_tools", "after_error",
                 "depth_bucket", "has_tool_history", "action_entropy"]


def feature_matrix(calls, idxs: Sequence[int], entropy=None) -> np.ndarray:
    return np.array([[phi(calls, i, entropy)[k] for k in FEATURE_ORDER] for i in idxs],
                    dtype=float)


def assert_consistent_features(router_features: Sequence[str],
                               matcher_features: Sequence[str]) -> None:
    """The router may not route on anything the matcher does not condition on."""
    extra = set(router_features) - set(matcher_features)
    if extra:
        raise AssertionError(
            f"router routes on {sorted(extra)} but the OPE matcher ignores them; "
            "the estimate would not describe this router"
        )


# ---------------------------------------------------------------------------
# 3. the extrapolation, isolated in one function
# ---------------------------------------------------------------------------


class RiskModel:
    """r_hat(phi, m) = P(this call goes wrong | state, model).

    y_i is observed ONLY for the model that actually ran. Predicting it for the
    other eight is the extrapolation, and it lives here so it can be pointed at.
    Model identity enters as a one-hot, which is the exchangeability assumption:
    two models at the same phi differ by a per-model offset, not by a different
    response surface. That is exactly the assumption the sensitivity sweep in
    ``ope.sensitivity_band`` puts a Gamma on.
    """

    def __init__(self, models: Sequence[str]):
        self.models = list(models)
        self.clf = None
        self.base_rate = 0.0

    def fit(self, X: np.ndarray, model_of_call: Sequence[str], y: np.ndarray,
            groups: Sequence[object], n_folds: int = 5) -> "RiskModel":
        """Fit a class-balanced model with out-of-fold, trajectory-level splits.

        ``groups`` must assign every call to its reconstructed trajectory. Calls
        from one trajectory share context and outcomes, so a call-level split
        would leak an almost identical prefix into validation.
        """
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict

        if len(X) != len(model_of_call) or len(X) != len(y) or len(y) != len(groups):
            raise ValueError("X, model_of_call, y, and groups must have the same length")
        Z = self._augment(X, model_of_call)
        yb = (y > 0.5).astype(int)
        self.base_rate = float(yb.mean())
        self.clf = LogisticRegression(max_iter=3000, C=1.0, class_weight="balanced")
        # cross-fitted OOF predictions, kept for the predictability check
        class_groups = [len(set(np.asarray(groups)[yb == label])) for label in (0, 1)]
        folds = min(n_folds, *class_groups)
        if len(np.unique(yb)) > 1 and folds >= 2:
            cv = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=0)
            self.oof = cross_val_predict(self.clf, Z, yb, cv=cv, groups=groups,
                                         method="predict_proba")[:, 1]
            self.clf.fit(Z, yb)
        else:                                   # degenerate label - say so loudly
            self.oof = np.full(len(yb), self.base_rate)
            self.clf = None
        return self

    def _augment(self, X: np.ndarray, model_of_call: Sequence[str]) -> np.ndarray:
        oh = np.zeros((len(X), len(self.models)))
        for r, m in enumerate(model_of_call):
            if m in self.models:
                oh[r, self.models.index(m)] = 1.0
        return np.hstack([X, oh])

    def predict_all_models(self, X: np.ndarray) -> np.ndarray:
        """(n_calls, n_models) risk table - the counterfactual column set."""
        if self.clf is None:
            return np.full((len(X), len(self.models)), self.base_rate)
        cols = []
        for m in self.models:
            cols.append(self.clf.predict_proba(self._augment(X, [m] * len(X)))[:, 1])
        return np.vstack(cols).T


# ---------------------------------------------------------------------------
# 4. the two checks that decide whether any of this means anything
# ---------------------------------------------------------------------------


def predictability_check(risk: RiskModel, y: np.ndarray) -> dict:
    """Does phi predict y_i above base rate? If not, the router has nothing to
    route on, and the honest move is to say so rather than ship noise."""
    from sklearn.metrics import roc_auc_score

    yb = (y > 0.5).astype(int)
    if len(np.unique(yb)) < 2:
        return {"auc": None, "base_rate": risk.base_rate,
                "verdict": "degenerate label - no failures observed"}
    auc = float(roc_auc_score(yb, risk.oof))
    return {"auc": auc, "base_rate": risk.base_rate,
            "verdict": "usable" if auc > 0.60 else "phi carries no per-call signal"}


def aggregation_check(labels: dict[int, CallLabel], trajs,
                      traj_outcome: dict[int, float]) -> dict:
    """Does the per-call label aggregate into the trajectory outcome you care
    about? If the correlation is flat, y_i is measuring something real but
    irrelevant, and optimising it will not move Y."""
    xs, ys = [], []
    for t in trajs:
        if t.traj_id not in traj_outcome:
            continue
        xs.append(float(np.mean([labels[c].y for c in t.call_idxs if c in labels] or [0.0])))
        ys.append(traj_outcome[t.traj_id])
    if len(xs) < 3:
        return {"n": len(xs), "r": None, "verdict": "too few trajectories"}
    r = float(np.corrcoef(xs, ys)[0, 1])
    return {"n": len(xs), "r": r,
            "verdict": "per-call label tracks the outcome" if abs(r) > 0.3
            else "per-call label does NOT explain the outcome"}


def granularity_sweep(calls, trajs, labels, sig_fns: dict[str, Callable]) -> list[dict]:
    """The state-signature granularity dial, swept.

    Coarse -> more matching power and coverage, more heterogeneity inside each
    stratum. Fine -> cleaner matches, empty cells. Report coverage against
    within-stratum label variance and pick the knee deliberately instead of
    inheriting whatever the first signature you wrote happened to give.
    """
    rows = []
    for name, fn in sig_fns.items():
        buckets: dict = defaultdict(list)
        for c in calls:
            if c.idx in labels:
                buckets[fn(calls, c.idx)].append(labels[c.idx].y)
        sizes = np.array([len(v) for v in buckets.values()])
        within = float(np.mean([np.var(v) for v in buckets.values() if len(v) > 1] or [0.0]))
        rows.append({
            "signature": name,
            "n_strata": len(buckets),
            "median_stratum": int(np.median(sizes)) if len(sizes) else 0,
            "singletons": int((sizes == 1).sum()),
            "within_variance": within,
        })
    return rows


# ---------------------------------------------------------------------------
# 5. assembly
# ---------------------------------------------------------------------------


def build_lattice(calls, traj, risk: RiskModel, models: Sequence[str],
                  entropy=None, allowed=None) -> Lattice:
    toks, prev = [], None
    for ci in traj.call_idxs:
        c = calls[ci]
        toks.append(CallTokens.from_calls(c, prev, c.output_items(calls)))
        prev = c
    X = feature_matrix(calls, traj.call_idxs, entropy)
    R = risk.predict_all_models(X)
    T = len(toks)
    return Lattice(
        toks=toks,
        models=list(models),
        risk=[list(map(float, R[i])) for i in range(T)],
        allowed=allowed or [[True] * len(models) for _ in range(T)],
    )


def uniform_risk_lattice(calls, traj, models: Sequence[str],
                         traj_risk: dict[str, float]) -> Lattice:
    """ABLATION: risk depends only on the model, not on the call.

    Under uniform attribution the DP degenerates to picking one model for the
    whole trajectory - because nothing distinguishes the calls and the cache
    penalty punishes any switch. So whatever your router gains over THIS comes
    entirely from the per-call signal. It is the cleanest way to isolate the
    contribution of phi, and it is a one-line ablation.
    """
    toks, prev = [], None
    for ci in traj.call_idxs:
        c = calls[ci]
        toks.append(CallTokens.from_calls(c, prev, c.output_items(calls)))
        prev = c
    T = len(toks)
    row = [float(traj_risk.get(m, 0.5)) for m in models]
    return Lattice(toks, list(models), [list(row) for _ in range(T)],
                   [[True] * len(models) for _ in range(T)])
