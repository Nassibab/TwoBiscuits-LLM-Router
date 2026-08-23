"""Multi-head calibrated risk model.

    r_hat(phi, m) = P(this call goes wrong | state features phi, model m)

Design decisions and why, since every one of them is defensible on a slide:

* SHARED TRUNK, PER-MODEL OFFSETS - not K independent models. Only one head is
  ever observed per call (one model serves a whole trajectory), so independent
  heads would each train on a disjoint, non-comparable slice. A pooled design
  matrix `phi (+) onehot(m) (+) a few phi x m interactions` shares the trunk,
  which is what makes a counterfactual head mean anything at all.

* IPW-WEIGHTED LOSS. If hard tasks were routed to the frontier model, an
  unweighted fit learns "frontier model fails more" and the router inverts.
  Weights come from the TRAJECTORY-level propensity on pre-treatment covariates.

* GROUPED CROSS-FITTING BY ROOT. Calls inside a trajectory are dependent, and
  retries share a prefix. Splitting on calls leaks; splitting on leaves leaks
  across forks. Split on the root.

* SELECTION ON BRIER, NOT AUC. The DP compares `lambda * risk` against dollars,
  so the number has to mean what it says. Ranking is not enough. Brier is
  reported with its Murphy decomposition (reliability - resolution +
  uncertainty) so you can see which half is failing.

* PER-HEAD ISOTONIC CALIBRATION. Base rates differ across models; one global
  calibrator would push every head toward the pooled rate and destroy exactly
  the between-model differences the router runs on.

* LOGISTIC IS THE DEFAULT, TREES ARE THE CHALLENGER. With ~10 features, grouped
  data and confounding, a small linear model usually ties or wins. The challenger
  only ships if it beats the default by more than cluster-bootstrap noise.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

try:  # sklearn >= 1.0
    from sklearn.model_selection import StratifiedGroupKFold as _KFold
    _STRATIFIED = True
except ImportError:  # pragma: no cover
    from sklearn.model_selection import GroupKFold as _KFold
    _STRATIFIED = False

try:  # optional challengers
    import lightgbm as lgb
    _HAS_LGB = True
except ImportError:  # pragma: no cover
    _HAS_LGB = False

try:
    from catboost import CatBoostClassifier
    _HAS_CAT = True
except ImportError:  # pragma: no cover
    _HAS_CAT = False


# ---------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------


def brier(p: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean((p - y) ** 2))


def murphy(p: np.ndarray, y: np.ndarray, n_bins: int = 10) -> dict:
    """Brier = reliability - resolution + uncertainty.

    reliability  how far predicted probabilities sit from observed rates (lower better)
    resolution   how much the predictions separate outcomes (higher better)
    uncertainty  irreducible, = ybar(1-ybar); depends only on the data
    """
    ybar = float(np.mean(y))
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, n_bins - 1)
    rel = res = 0.0
    n = len(y)
    for k in range(n_bins):
        mask = idx == k
        nk = int(mask.sum())
        if nk == 0:
            continue
        pk, yk = float(p[mask].mean()), float(y[mask].mean())
        rel += nk / n * (pk - yk) ** 2
        res += nk / n * (yk - ybar) ** 2
    return {"brier": brier(p, y), "reliability": rel, "resolution": res,
            "uncertainty": ybar * (1 - ybar)}


def ece(p: np.ndarray, y: np.ndarray, n_bins: int = 10) -> float:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, n_bins - 1)
    out, n = 0.0, len(y)
    for k in range(n_bins):
        mask = idx == k
        if mask.sum() == 0:
            continue
        out += mask.sum() / n * abs(float(p[mask].mean()) - float(y[mask].mean()))
    return float(out)


def reliability_curve(p: np.ndarray, y: np.ndarray, n_bins: int = 10) -> list[dict]:
    """Rows for the reliability plot. Ship this, not just a scalar."""
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, n_bins - 1)
    rows = []
    for k in range(n_bins):
        mask = idx == k
        if mask.sum() == 0:
            continue
        rows.append({"bin": k, "lo": float(edges[k]), "hi": float(edges[k + 1]),
                     "n": int(mask.sum()), "mean_pred": float(p[mask].mean()),
                     "observed": float(y[mask].mean())})
    return rows


def cluster_bootstrap_brier_diff(pa: np.ndarray, pb: np.ndarray, y: np.ndarray,
                                 groups: np.ndarray, n_boot: int = 400,
                                 seed: int = 0) -> dict:
    """Is model A's Brier better than B's by more than resampling noise?

    Resamples GROUPS (trajectories), not rows - rows inside a trajectory are
    dependent and row-bootstrap would shrink the interval by roughly sqrt(T).
    """
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    index = {g: np.flatnonzero(groups == g) for g in uniq}
    diffs = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        rows = np.concatenate([index[g] for g in pick])
        diffs[b] = brier(pa[rows], y[rows]) - brier(pb[rows], y[rows])
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    point = brier(pa, y) - brier(pb, y)
    return {"diff": float(point), "ci95": (float(lo), float(hi)),
            "a_better": bool(hi < 0.0)}


# ---------------------------------------------------------------------------
# weights
# ---------------------------------------------------------------------------


def ipw_weights(propensity_of_observed: np.ndarray,
                model_of_call: Sequence[str] | None = None,
                clip: float = 0.05) -> np.ndarray:
    """Stabilised, clipped inverse-propensity weights.

        sw_i = P(m_i) / e_{m_i}(X_i)

    The numerator is the MARGINAL frequency of the observed model - per arm,
    not a global mean. That is the textbook stabilisation for marginal
    structural models, and it matters: normalising by a single global mean
    leaves the arms differently scaled and only partially decorrelates
    treatment from the confounder.

    Pass the propensity of the model that ACTUALLY ran, computed at the
    trajectory level from pre-treatment covariates only. Pass ones to disable
    (correct when the assignment-predictability AUC came back at chance).
    """
    e = np.clip(np.asarray(propensity_of_observed, dtype=float), clip, 1 - clip)
    if model_of_call is None:
        w = 1.0 / e
        return w / w.mean()
    mo = np.asarray(model_of_call)
    num = np.empty(len(e))
    for m in np.unique(mo):
        mask = mo == m
        num[mask] = mask.mean()                      # marginal P(m)
    w = num / e
    return w / w.mean()                              # scale only; ratios preserved


# ---------------------------------------------------------------------------
# the model
# ---------------------------------------------------------------------------


@dataclass
class FitReport:
    backend: str
    n: int
    n_groups: int
    base_rate: float
    brier: float
    murphy: dict
    ece: float
    auc: float | None
    per_head: dict = field(default_factory=dict)
    challenger: dict | None = None
    reliability: list = field(default_factory=list)

    def summary(self) -> str:
        a = "n/a" if self.auc is None else f"{self.auc:.3f}"
        return (f"[{self.backend}] n={self.n} groups={self.n_groups} "
                f"base={self.base_rate:.3f} brier={self.brier:.4f} "
                f"(rel={self.murphy['reliability']:.4f} "
                f"res={self.murphy['resolution']:.4f}) "
                f"ece={self.ece:.3f} auc={a}")


class MultiHeadRiskModel:
    """Shared-trunk, per-model-head risk estimator with per-head calibration."""

    def __init__(self, models: Sequence[str], feature_names: Sequence[str],
                 interactions: Sequence[str] = (),
                 backend: str = "auto", n_splits: int = 5,
                 monotone: dict[str, int] | None = None,
                 random_state: int = 0):
        """
        interactions : trunk feature names to cross with the model indicator.
            Keep this list SHORT and pre-specified - these are the features you
            believe capability actually interacts with, and each one costs
            |models| parameters. Good defaults: 'after_error', 'action_entropy'.
        backend : 'logistic' | 'lightgbm' | 'auto'
            'auto' fits both and keeps the challenger only if it wins on
            cross-fitted Brier by more than cluster-bootstrap noise.
        monotone : optional {feature_name: +1/-1} sign constraints, used by the
            tree backend. Cheap variance reduction where you know the direction.
        """
        self.models = list(models)
        self.features = list(feature_names)
        self.interactions = [f for f in interactions if f in self.features]
        self.backend = backend
        self.n_splits = n_splits
        self.monotone = monotone or {}
        self.random_state = random_state

        self._est = None
        self._cal: dict[str, IsotonicRegression] = {}
        self._global_cal: IsotonicRegression | None = None
        self.report: FitReport | None = None

    # -- design matrix ------------------------------------------------------

    def _design(self, X: np.ndarray, model_of_row: Sequence[str]) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        n, K = len(X), len(self.models)
        oh = np.zeros((n, K))
        for i, m in enumerate(model_of_row):
            if m in self.models:
                oh[i, self.models.index(m)] = 1.0
        blocks = [X, oh]
        for f in self.interactions:                    # phi_f x onehot(m)
            col = X[:, self.features.index(f)][:, None]
            blocks.append(oh * col)
        return np.hstack(blocks)

    def _design_names(self) -> list[str]:
        names = list(self.features) + [f"is:{m}" for m in self.models]
        for f in self.interactions:
            names += [f"{f}*{m}" for m in self.models]
        return names

    def _monotone_vector(self) -> list[int]:
        base = [self.monotone.get(f, 0) for f in self.features]
        return base + [0] * (len(self.models) * (1 + len(self.interactions)))

    # -- estimators ---------------------------------------------------------

    def _make(self, kind: str):
        if kind == "logistic":
            return LogisticRegression(max_iter=5000, C=1.0,
                                      random_state=self.random_state)
        if kind == "catboost":
            if not _HAS_CAT:
                raise RuntimeError("catboost not installed")
            return CatBoostClassifier(
                iterations=500, learning_rate=0.05, depth=6, l2_leaf_reg=6.0,
                loss_function="Logloss", auto_class_weights="Balanced",
                random_seed=self.random_state, verbose=0, allow_writing_files=False)
        if kind == "lightgbm":
            if not _HAS_LGB:
                raise RuntimeError("lightgbm not installed")
            return lgb.LGBMClassifier(
                n_estimators=300, learning_rate=0.05, num_leaves=15,
                min_child_samples=40, subsample=0.9, colsample_bytree=0.9,
                reg_lambda=1.0, monotone_constraints=self._monotone_vector(),
                random_state=self.random_state, verbose=-1)
        raise ValueError(kind)

    def _oof(self, kind: str, Z: np.ndarray, y: np.ndarray,
             groups: np.ndarray, w: np.ndarray) -> np.ndarray:
        """Cross-fitted out-of-fold probabilities. Nuisance fitted on K-1 folds,
        predicted on the held-out one - the standard DML construction, and the
        difference between an estimate and an estimator."""
        n_splits = min(self.n_splits, len(np.unique(groups)))
        if n_splits < 2:
            est = self._make(kind).fit(Z, y, sample_weight=w)
            return est.predict_proba(Z)[:, 1]
        splitter = _KFold(n_splits=n_splits, shuffle=True,
                          random_state=self.random_state) if _STRATIFIED \
            else _KFold(n_splits=n_splits)
        oof = np.zeros(len(y))
        args = (Z, y, groups)
        for tr, te in (splitter.split(*args) if _STRATIFIED else splitter.split(Z, y, groups)):
            if len(np.unique(y[tr])) < 2:
                oof[te] = float(y[tr].mean())
                continue
            est = self._make(kind).fit(Z[tr], y[tr], sample_weight=w[tr])
            oof[te] = est.predict_proba(Z[te])[:, 1]
        return oof

    # -- fit ----------------------------------------------------------------

    def fit(self, X: np.ndarray, model_of_call: Sequence[str], y: np.ndarray,
            groups: Sequence, propensity_of_observed: np.ndarray | None = None):
        X = np.asarray(X, dtype=float)
        y = (np.asarray(y) > 0.5).astype(int)
        groups = np.asarray(groups)
        mo = list(model_of_call)
        Z = self._design(X, mo)

        w = np.ones(len(y)) if propensity_of_observed is None \
            else ipw_weights(propensity_of_observed, mo)

        if len(np.unique(y)) < 2:                      # degenerate - say so loudly
            self._est = None
            self.base_rate = float(y.mean())
            self.report = FitReport("degenerate", len(y), len(np.unique(groups)),
                                    self.base_rate, brier(np.full(len(y), y.mean()), y),
                                    murphy(np.full(len(y), y.mean()), y), 0.0, None)
            return self

        candidates = {"logistic": self._oof("logistic", Z, y, groups, w)}
        if self.backend in ("lightgbm", "auto") and _HAS_LGB:
            candidates["lightgbm"] = self._oof("lightgbm", Z, y, groups, w)
        if self.backend in ("catboost", "auto") and _HAS_CAT:
            candidates["catboost"] = self._oof("catboost", Z, y, groups, w)

        challenger = None
        if self.backend != "auto" and self.backend in candidates:
            chosen = self.backend
        else:
            # every challenger must beat logistic by more than cluster-bootstrap
            # noise; ties go to the simpler, more defensible model
            chosen, challenger = "logistic", {}
            for k in candidates:
                if k == "logistic":
                    continue
                cmp = cluster_bootstrap_brier_diff(candidates[k],
                                                   candidates["logistic"], y,
                                                   groups, seed=self.random_state)
                challenger[f"{k}_minus_logistic"] = cmp
                if cmp["a_better"] and (chosen == "logistic" or
                                        brier(candidates[k], y) <
                                        brier(candidates[chosen], y)):
                    chosen = k

        oof = candidates[chosen]

        # Calibration must ALSO be cross-fitted. Fitting the isotonic maps on the
        # same predictions you then score gives ece ~ 0 by construction - the
        # calibrator memorises the empirical rates. Split the groups in two,
        # fit on one half, score the other, and swap. The deployed maps are fit
        # on everything afterwards; only the REPORTED numbers use the split.
        rng = np.random.default_rng(self.random_state)
        uniq = np.unique(groups)
        half = set(rng.choice(uniq, size=len(uniq) // 2, replace=False).tolist())
        side = np.array([g in half for g in groups])

        cal_oof = np.empty(len(y))
        for fit_mask, score_mask in ((side, ~side), (~side, side)):
            if score_mask.sum() == 0 or len(np.unique(y[fit_mask])) < 2:
                cal_oof[score_mask] = oof[score_mask]
                continue
            maps = self._fit_cal(oof[fit_mask], y[fit_mask],
                                 [mo[i] for i in np.flatnonzero(fit_mask)],
                                 w[fit_mask])
            cal_oof[score_mask] = self._apply_maps(
                oof[score_mask], [mo[i] for i in np.flatnonzero(score_mask)], *maps)

        # deployed calibrators: fit on everything
        self._cal, self._global_cal = self._fit_cal(oof, y, mo, w)

        self._est = self._make(chosen).fit(Z, y, sample_weight=w)
        self._kind = chosen
        per_head = {}
        for m in self.models:
            rows = np.flatnonzero(np.array(mo) == m)
            if len(rows) < 20:
                per_head[m] = {"n": int(len(rows)), "note": "too few rows to assess"}
                continue
            per_head[m] = {"n": int(len(rows)), "base_rate": float(y[rows].mean()),
                           "brier": brier(cal_oof[rows], y[rows]),
                           "ece": ece(cal_oof[rows], y[rows]),
                           "calibrated_separately": m in self._cal}

        self.base_rate = float(y.mean())
        self.report = FitReport(
            backend=chosen, n=len(y), n_groups=int(len(np.unique(groups))),
            base_rate=self.base_rate, brier=brier(cal_oof, y),
            murphy=murphy(cal_oof, y), ece=ece(cal_oof, y),
            auc=float(roc_auc_score(y, cal_oof)),
            per_head=per_head, challenger=challenger,
            reliability=reliability_curve(cal_oof, y))
        self._oof_cal, self._y, self._groups, self._mo = cal_oof, y, groups, mo
        return self

    # -- predict ------------------------------------------------------------

    def _fit_cal(self, raw: np.ndarray, y: np.ndarray, model_of_row: Sequence[str],
                 w: np.ndarray | None = None):
        """Per-head isotonic maps + a global fallback.

        Per head, because base rates differ across models; a single global map
        would drag every head toward the pooled rate and erase exactly the
        between-model differences the router runs on. Heads with too few rows
        fall back to the global map rather than overfitting a private one.

        THE WEIGHTS MATTER HERE. Isotonic regression maps predictions onto the
        EMPIRICAL outcome rates of the data it is fitted to. Fit it against
        unweighted y and it re-imposes the confounded rates, silently undoing
        the IPW correction applied during training - two individually correct
        components combining into a wrong router. Pass the same weights.
        """
        w = np.ones(len(y)) if w is None else np.asarray(w, dtype=float)
        glob = IsotonicRegression(y_min=0.0, y_max=1.0,
                                  out_of_bounds="clip").fit(raw, y, sample_weight=w)
        per: dict[str, IsotonicRegression] = {}
        mo = np.asarray(model_of_row)
        for m in self.models:
            rows = np.flatnonzero(mo == m)
            if len(rows) >= 50 and len(np.unique(y[rows])) > 1:
                per[m] = IsotonicRegression(
                    y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(
                        raw[rows], y[rows], sample_weight=w[rows])
        return per, glob

    @staticmethod
    def _apply_maps(raw: np.ndarray, model_of_row: Sequence[str],
                    per: dict, glob) -> np.ndarray:
        out = np.empty(len(raw), dtype=float)
        for i, m in enumerate(model_of_row):
            cal = per.get(m, glob)
            out[i] = cal.predict([raw[i]])[0] if cal is not None else raw[i]
        return np.clip(out, 1e-6, 1 - 1e-6)

    def _apply_cal(self, raw: np.ndarray, model_of_row: Sequence[str]) -> np.ndarray:
        return self._apply_maps(raw, model_of_row, self._cal, self._global_cal)

    def predict_all(self, X: np.ndarray) -> np.ndarray:
        """(n_calls, n_models) calibrated risk table - the counterfactual columns."""
        X = np.asarray(X, dtype=float)
        if self._est is None:
            return np.full((len(X), len(self.models)), getattr(self, "base_rate", 0.5))
        cols = []
        for m in self.models:
            raw = self._est.predict_proba(self._design(X, [m] * len(X)))[:, 1]
            cols.append(self._apply_cal(raw, [m] * len(X)))
        return np.vstack(cols).T

    # -- the diagnostic that decides whether the heads are decorative --------

    def counterfactual_head_reliability(self) -> dict:
        """Evaluate head m ONLY on rows where m actually ran.

        A head that cannot predict its own observed data has no business
        producing counterfactual estimates for states it never saw. This is the
        cheapest honest test of the extrapolation, and it belongs on a slide.
        """
        out = {}
        for m in self.models:
            rows = np.flatnonzero(np.array(self._mo) == m)
            if len(rows) < 30 or len(np.unique(self._y[rows])) < 2:
                out[m] = {"n": int(len(rows)), "verdict": "insufficient own data"}
                continue
            p, yy = self._oof_cal[rows], self._y[rows]
            b, b0 = brier(p, yy), brier(np.full(len(yy), yy.mean()), yy)
            skill = 1.0 - b / b0 if b0 > 0 else 0.0
            out[m] = {"n": int(len(rows)), "brier": b, "brier_baseline": b0,
                      "skill": float(skill), "ece": ece(p, yy),
                      "verdict": "usable" if skill > 0.02 else
                                 "no skill over base rate - treat this head as a prior"}
        return out

    def coefficients(self) -> list[tuple[str, float]]:
        """Readable trunk + offsets. Criterion 1 asks you to point at something."""
        if self._kind != "logistic" or self._est is None:
            return []
        return sorted(zip(self._design_names(), self._est.coef_[0]),
                      key=lambda kv: -abs(kv[1]))


class SegmentedRiskModel:
    """Two heads-of-heads: one for tool-call steps, one for everything else.

    WHY THIS EXISTS. Fitting only on tool-call steps was right for accuracy -
    model identity scores AUC 0.645 there versus 0.504 over all steps, because
    message and reasoning steps cannot fail in the environment's sense. But
    once the label includes the SILENT failure modes, message steps can fail:
    fabrication happens in the final message, and result-ignore is scored on
    the emission that should have used the tool output.

    Zeroing risk on non-call steps therefore discards real failures. Measured
    on chunk 01: 722 of 1,637 composite failures (44%) sit on non-call steps,
    which is exactly the -43.9% shortfall the identity placebo reported. The
    placebo was not detecting model bias; it was detecting a whole segment
    priced at zero.

    Segmenting keeps the accuracy gain on tool-call steps and prices the rest.
    """

    def __init__(self, models: Sequence[str], feature_names: Sequence[str], **kw):
        self.models = list(models)
        self.call = MultiHeadRiskModel(models, feature_names, **kw)
        self.noncall = MultiHeadRiskModel(models, feature_names, **kw)
        self.reports: dict = {}

    def fit(self, X, model_of_call, y, groups, is_call, propensity=None):
        mo = np.asarray(model_of_call)
        is_call = np.asarray(is_call, dtype=bool)
        for name, mask, est in (("call", is_call, self.call),
                                ("noncall", ~is_call, self.noncall)):
            if mask.sum() < 50 or len(np.unique(y[mask])) < 2:
                self.reports[name] = None
                continue
            p = None if propensity is None else propensity[mask]
            est.fit(X[mask], list(mo[mask]), y[mask], groups[mask],
                    propensity_of_observed=p)
            self.reports[name] = est.report
        return self

    def predict_all(self, X, is_call) -> np.ndarray:
        is_call = np.asarray(is_call, dtype=bool)
        out = np.zeros((len(X), len(self.models)))
        if is_call.any() and self.reports.get("call") is not None:
            out[is_call] = self.call.predict_all(X[is_call])
        if (~is_call).any() and self.reports.get("noncall") is not None:
            out[~is_call] = self.noncall.predict_all(X[~is_call])
        return out

    def summary(self) -> str:
        parts = []
        for k, r in self.reports.items():
            parts.append(f"{k}: {r.summary()}" if r else f"{k}: not fitted")
        return "\n  ".join(parts)
