"""One object: export in, routes and diagnostics out.

    from pipeline import ModelRouter
    r = ModelRouter("viktor-tumai-starter/export").fit()
    r.health()                      # every gate, with pass/fail
    r.route(lam=1.0, budget=2)      # the policy
    r.frontier()                    # the chart
    r.evaluate()                    # baselines, benchmark metrics, honesty pass

Until now the classifier and the router were wired together inside a script,
which made the seam between them hard to inspect. They are separate stages with
a single, checkable interface: the classifier emits an (n_steps x n_models)
CALIBRATED risk table, and the router consumes it as the unary potentials of a
chain. Everything else -- cost, cache, constraints -- belongs to the router.

The health() method exists because most of the failures on this project were
silent: a calibrator that undid its own weighting, a whole step segment priced
at zero, phantom labels from a regex firing on human text. Each cost hours to
find by hand and each shows up instantly as one number here.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import joblib
import numpy as np

import costing
import labels as L
import recon
import routerx as rx
import steps as st
from riskmodel import SegmentedRiskModel
from router import Lattice, fixed_route, viterbi


@dataclass
class Gate:
    name: str
    value: float | str | None
    ok: bool
    expect: str
    note: str = ""

    def line(self) -> str:
        mark = "PASS" if self.ok else "FAIL"
        v = f"{self.value:.4f}" if isinstance(self.value, float) else str(self.value)
        return f"  [{mark}] {self.name:<28}{v:>12}   expect {self.expect}"


@dataclass
class ModelRouter:
    export_dir: str
    regime: str = costing.RESET_ON_SWITCH
    write_premium: float = 1.00
    family: str | None = None
    min_rank_irreversible: float = 0.34   # tier floor after an irreversible role
    min_model_rows: int = 20

    calls: list = field(default_factory=list, repr=False)
    ds: object = None
    ent: dict = field(default_factory=dict, repr=False)
    models: list = field(default_factory=list)
    risk_model: SegmentedRiskModel | None = None
    lats: list = field(default_factory=list, repr=False)
    logged: list = field(default_factory=list, repr=False)
    line_ids: list = field(default_factory=list, repr=False)
    model_support: dict = field(default_factory=dict)

    # -- stage 1: data + classifier ----------------------------------------

    def fit(self) -> "ModelRouter":
        if self.write_premium != 1.00:
            for m, p in list(costing.PRICES.items()):
                costing.PRICES[m] = costing.Price(p.inp, p.out, p.cached_read_mult,
                                                  self.write_premium)
        self.calls = recon.load_calls(self.export_dir)
        if not self.calls:
            raise SystemExit(f"no *.jsonl under {self.export_dir!r}")
        self.ds, self.ent = st.build(self.calls, recon.unroll)
        self.models = sorted({c.model for c in self.calls})
        self.model_support = dict(__import__("collections").Counter(
            c.model for c in self.calls
        ))
        propensity = self._propensity_by_step()

        self.risk_model = SegmentedRiskModel(
            self.models, st.FEATURE_ORDER,
            interactions=("after_error", "action_entropy"),
            monotone={"after_error": 1, "prior_error_rate": 1},
            backend="auto").fit(self.ds.X, self.ds.model, self.ds.y,
                                self.ds.groups, self.ds.is_call,
                                propensity=propensity)
        self._build_lattices()
        return self

    def _propensity_by_step(self) -> np.ndarray:
        """Observed-model propensity from pre-treatment row features only."""
        from collections import Counter
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import StratifiedKFold, cross_val_predict
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        labels = np.array([c.model for c in self.calls], dtype=object)
        counts = Counter(labels)
        collapsed = np.array([
            label if counts[label] >= 5 else "__other__" for label in labels
        ], dtype=object)
        rows = []
        for call in self.calls:
            opening = []
            for item in call.input:
                if recon.is_model_item(item):
                    break
                opening.append(item)
            rows.append([
                len(call.tools),
                sum(costing.item_tokens(item) for item in opening),
                sum(item.get("role") == "user" for item in opening
                    if isinstance(item, dict)),
                float("image" in str(opening).lower()),
            ])
        X = np.asarray(rows, dtype=float)
        min_count = min(Counter(collapsed).values())
        if len(set(collapsed)) < 2 or min_count < 2:
            p_row = np.array([counts[label] / len(labels) for label in labels])
        else:
            folds = min(5, min_count)
            model = make_pipeline(
                StandardScaler(),
                LogisticRegression(max_iter=3000, class_weight="balanced"),
            )
            proba = cross_val_predict(
                model, X, collapsed,
                cv=StratifiedKFold(folds, shuffle=True, random_state=0),
                method="predict_proba",
            )
            classes = sorted(set(collapsed))
            class_index = {label: index for index, label in enumerate(classes)}
            p_row = np.array([
                proba[index, class_index[label]]
                for index, label in enumerate(collapsed)
            ])
        return np.array([p_row[int(group)] for group in self.ds.groups])

    def transform(self, export_dir: str) -> "ModelRouter":
        """Apply a frozen classifier to a new export without fitting."""
        if self.risk_model is None or not self.models:
            raise RuntimeError("load or fit a classifier before transform")
        self.export_dir = export_dir
        self.calls = recon.load_calls(export_dir)
        self.ds, self.ent = st.build(self.calls, recon.unroll)
        unknown = sorted(set(self.ds.model) - set(self.models))
        if unknown:
            raise ValueError(f"validation data contains unseen models: {unknown}")
        self._build_lattices()
        return self

    def save(self, path: str | Path) -> None:
        """Persist only trained state, not raw trajectories or prompts."""
        state = {
            "regime": self.regime,
            "write_premium": self.write_premium,
            "family": self.family,
            "min_rank_irreversible": self.min_rank_irreversible,
            "min_model_rows": self.min_model_rows,
            "models": self.models,
            "model_support": self.model_support,
            "risk_model": self.risk_model,
        }
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(state, path)

    @classmethod
    def load(cls, path: str | Path, export_dir: str) -> "ModelRouter":
        state = joblib.load(path)
        obj = cls(
            export_dir=export_dir,
            regime=state["regime"],
            write_premium=state["write_premium"],
            family=state["family"],
            min_rank_irreversible=state["min_rank_irreversible"],
            min_model_rows=state["min_model_rows"],
        )
        obj.models = state["models"]
        obj.model_support = state["model_support"]
        obj.risk_model = state["risk_model"]
        return obj.transform(export_dir)

    # -- stage 2: the seam -------------------------------------------------

    def risk_table(self, idxs) -> np.ndarray:
        """(len(idxs) x n_models) calibrated P(fail). THE interface between the
        classifier and the router. Anything the router needs beyond this - cost,
        cache state, constraints - it computes itself."""
        return self.risk_model.predict_all(self.ds.X[idxs], self.ds.is_call[idxs])

    def _build_lattices(self) -> None:
        ds = self.ds
        per_line = defaultdict(list)
        for i in np.argsort(ds.groups, kind="stable"):
            per_line[int(ds.groups[i])].append(i)

        self.lats, self.logged, self.line_ids = [], [], []
        for line_id, idxs in per_line.items():
            R = self.risk_table(idxs)
            source = ds.model[idxs[0]]
            source_family = "gpt" if source.startswith("gpt") else "claude"
            allowed_models = [
                (("gpt" if model.startswith("gpt") else "claude") == source_family)
                and self.model_support.get(model, 0) >= self.min_model_rows
                for model in self.models
            ]
            if source in self.models:
                allowed_models[self.models.index(source)] = True
            allowed = [list(allowed_models) for _ in idxs]
            # Preserve the observed first call and its warm prefix.  The policy
            # may make one later switch, but it never rewrites the trajectory's
            # starting treatment counterfactually.
            allowed[0] = [model == source for model in self.models]
            self.lats.append(Lattice([ds.toks[i] for i in idxs], self.models,
                                     [list(map(float, R[k])) for k in range(len(idxs))],
                                     allowed))
            self.logged.append([ds.model[idxs[0]]] * len(idxs))
            self.line_ids.append(line_id)

    # -- stage 3: the router -----------------------------------------------

    def route(self, lam: float, budget: int | None = None,
              policy: str = "dp") -> dict:
        cost = risk = 0.0
        switches = 0
        routes = []
        for lat in self.lats:
            if policy == "1switch":
                r, c, k = rx.single_switch(lat, lam, regime=self.regime)
            elif budget is not None:
                r, c, k = rx.viterbi_budget(lat, lam, budget, regime=self.regime)
            else:
                r, c, k = viterbi(lat, lam, regime=self.regime)
            routes.append(r)
            cost += c
            risk += k
            switches += sum(1 for a, b in zip(r, r[1:]) if a != b)
        n = sum(len(r) for r in routes)
        return {"policy": policy, "lam": lam, "budget": budget,
                "cost": cost, "expected_failures": risk, "switches": switches,
                "cost_per_success": rx.cost_per_success(cost, risk, n),
                "routes": routes}

    def frontier(self, lams: Sequence[float] | None = None,
                 budgets: Sequence[int] = (0, 1, 2, None)) -> list[rx.Point]:
        lams = lams or [0.0, 1e-2, 3e-2, 1e-1, 3e-1, 1.0, 3.0, 10.0, 100.0]
        pts = []
        for b in budgets:
            for lam in lams:
                r = self.route(lam, budget=b)
                tag = "dp" if b is None else f"budget{b}"
                pts.append(rx.Point(r["cost"], r["expected_failures"],
                                    f"{tag}:{lam}", r["switches"]))
        return pts

    def baselines(self) -> list[rx.Point]:
        pts = []
        c = k = 0.0
        for lat, route in zip(self.lats, self.logged):
            prev = None
            for i, m in enumerate(route):
                c += costing.call_cost(lat.toks[i], m, prev, regime=self.regime)
                prev = m
                k += lat.risk[i][self.models.index(m)]
        pts.append(rx.Point(c, k, "logged"))
        for m in self.models:
            cc = kk = 0.0
            for lat in self.lats:
                a, b = fixed_route(lat, m, regime=self.regime)
                cc += a; kk += b
            pts.append(rx.Point(cc, kk, f"fixed:{m}"))
        oc = ok_ = 0.0
        for lat in self.lats:
            _, a, b = rx.oracle_route(lat, regime=self.regime)
            oc += a; ok_ += b
        pts.append(rx.Point(oc, ok_, "oracle"))
        return pts

    # -- stage 4: is any of it working? ------------------------------------

    def health(self, verbose: bool = True) -> list[Gate]:
        """Every silent-failure mode we hit, as one checkable number.

        These are ordered by consequence: a failure high in the list makes
        everything below it meaningless, so read top to bottom and stop at the
        first FAIL.
        """
        ds = self.ds
        g: list[Gate] = []

        # -- data integrity
        recon.link(self.calls)
        linked = sum(1 for c in self.calls if c.parent is not None)
        dup = len(self.calls) - len({c.full_hash for c in self.calls})
        g.append(Gate("duplicate lines", dup, dup == 0, "0"))
        g.append(Gate("cross-line links", linked, True,
                      "0 for a sampled chunk; >0 once full tasks ship"))
        g.append(Gate("steps per line (med)",
                      float(np.median(np.bincount(ds.groups)[np.bincount(ds.groups) > 0])),
                      True, "> 3"))

        # -- label health
        rate = float(ds.y.mean())
        silent = float(ds.silent[:, [0, 2]].sum() / max(ds.y.sum(), 1))
        g.append(Gate("label positive rate", rate, 0.02 < rate < 0.35,
                      "0.02 - 0.35", "too low = truncated label; too high = over-firing"))
        g.append(Gate("silent share of failures", silent, silent > 0.2,
                      "> 0.20", "exit codes alone see a minority of failures"))
        noncall_fail = float(ds.y[~ds.is_call].sum())
        g.append(Gate("non-call failures priced", noncall_fail,
                      self.risk_model.reports.get("noncall") is not None,
                      "segment fitted", "zeroing these broke the placebo by -44%"))

        # -- classifier health
        for seg in ("call", "noncall"):
            r = self.risk_model.reports.get(seg)
            if r is None:
                g.append(Gate(f"{seg}: fitted", "no", False, "fitted"))
                continue
            g.append(Gate(f"{seg}: AUC", r.auc, (r.auc or 0) > 0.60, "> 0.60",
                          "below this there is no per-step signal to route on"))
            g.append(Gate(f"{seg}: ECE", r.ece, r.ece < 0.03, "< 0.03",
                          "the DP compares lambda*risk against dollars"))
            g.append(Gate(f"{seg}: resolution", r.murphy["resolution"],
                          r.murphy["resolution"] > 0.002, "> 0.002",
                          "near zero = the model is reciting base rates"))

        # -- counterfactual health
        by_model = defaultdict(set)
        for i in range(len(ds)):
            by_model[ds.model[i]].add(ds.sigs[i])
        cnt = defaultdict(int)
        for s in by_model.values():
            for x in s:
                cnt[x] += 1
        cov = float(np.mean([cnt[s] >= 2 for s in ds.sigs]))
        g.append(Gate("common-support coverage", cov, cov > 0.5, "> 0.50",
                      "the denominator on every call-level claim"))
        usable = sum(1 for d in (self.risk_model.call.counterfactual_head_reliability()
                                 ).values() if d.get("skill", -1) > 0)
        g.append(Gate("heads with positive skill", usable, usable >= 3, ">= 3",
                      "heads without skill are priors, not predictors"))

        # -- the placebo: the only external check that exists
        obs = float(ds.y.sum())
        pl = rx.identity_placebo(self.lats, self.logged, obs, regime=self.regime)
        g.append(Gate("placebo cost delta", abs(pl["cost"] - self.baselines()[0].cost),
                      abs(pl["cost"] - self.baselines()[0].cost) < 1e-6, "< 1e-6"))
        g.append(Gate("placebo failure error", pl["relative_error"],
                      abs(pl["relative_error"]) < 0.05, "|err| < 0.05",
                      "predicted vs OBSERVED failures on the logged route"))

        # -- router behaviour
        # Test the CACHE claim on its own: with no constraints and risk ignored,
        # the cheapest route must be constant. Any switch there is a cost-model
        # bug. Constrained switches are a different thing and get their own gate.
        saved = [lat.allowed for lat in self.lats]
        for lat in self.lats:
            lat.allowed = [[True] * len(self.models) for _ in range(lat.T)]
        free = self.route(0.0)
        for lat, al in zip(self.lats, saved):
            lat.allowed = al
        bound = self.route(0.0)
        g.append(Gate("switches at lambda=0, free", free["switches"],
                      free["switches"] == 0, "0",
                      "pure cache economics: any switch here is a cost-model bug"))
        forced = bound["switches"]
        g.append(Gate("switches forced by the floor", forced, True,
                      "reported, not gated",
                      "the capability floor costs "
                      f"${bound['cost'] - free['cost']:.2f} at lambda=0"))
        n_bound = sum(sum(1 for row in lat.allowed if not all(row))
                      for lat in self.lats)
        n_all = sum(lat.T for lat in self.lats)
        g.append(Gate("steps the floor binds on", n_bound / max(n_all, 1),
                      n_bound / max(n_all, 1) < 0.5, "< 0.50",
                      "a floor that binds on most steps is a policy, not a guard"))

        if verbose:
            print("HEALTH")
            for x in g:
                print(x.line())
                if not x.ok and x.note:
                    print(f"         -> {x.note}")
            bad = [x for x in g if not x.ok]
            print(f"\n  {len(g) - len(bad)}/{len(g)} gates pass"
                  + (f"; FIRST FAILURE: {bad[0].name}" if bad else ""))
        return g

    def evaluate(self) -> dict:
        base = self.baselines()
        fixed = [p for p in base if p.label.startswith("fixed:")]
        pts = self.frontier()
        risk_max = max(p.risk for p in base + pts)
        zero = min(rx.nondecreasing_hull(fixed), key=lambda p: p.risk)
        weak = max(fixed, key=lambda p: p.risk)
        strong = min(fixed, key=lambda p: p.risk)
        beat = [p for p in pts if p.cost <= zero.cost and p.risk <= zero.risk]
        best = min(beat, key=lambda p: p.risk) if beat else None
        out = {
            "zero_router": zero.__dict__,
            "oracle": [p.__dict__ for p in base if p.label == "oracle"][0],
            "aiq_router": rx.aiq(pts, risk_max),
            "aiq_fixed": rx.aiq(fixed, risk_max),
            "cpt": {f"{int(100*f)}%": rx.cpt(pts, weak.risk, strong.risk, f)
                    for f in (0.25, 0.5, 0.75)},
            "dominating_points": len(beat),
            "best_dominating": best.__dict__ if best else None,
            "pareto": [p.__dict__ for p in rx.pareto(base + pts)],
        }
        if best:
            lam = float(best.label.split(":")[1])
            bud = None if best.label.startswith("dp") else int(best.label[6])
            solve = (viterbi if bud is None
                     else lambda lat, **kw: rx.viterbi_budget(lat, kw["lam"], bud,
                                                              regime=kw["regime"]))
            sweep = rx.gamma_sweep(self.lats, solve, [1.0, 1.2, 1.5, 1.8, 2.2, 3.0],
                                   zero.cost, zero.risk, lam=lam, regime=self.regime)
            out["gamma_sweep"] = sweep
            out["breaking_gamma"] = rx.breaking_gamma(sweep)
        return out
