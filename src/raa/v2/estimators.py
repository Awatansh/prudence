"""Estimators: heuristic, logistic (L2 + isotonic), oracle (labelled upper bound, N3). FR4."""
from __future__ import annotations

from raa.v2 import features as F
from raa.v2.policy import Slot, StepEstimate
from raa.v2.registry import Registry, slot_type


def _clip(x, hi=0.95):
    return max(0.0, min(hi, x))


def build_slots(f: dict, state, reg: Registry) -> tuple:
    """One Slot per missing arg. pi = 0 when no tool supplies it or only the user knows it."""
    done = {t for t, *_ in state.tool_results}
    multi = {t for t, _a, r in state.tool_results if isinstance(r, (list, tuple)) and len(r) > 1}
    out = []
    for name in f["missing"]:
        st = slot_type(name)
        provs = reg.providers(st)
        pi = 0.0 if (f["only_user_knows"] or not provs) else reg.p_found(st)
        # a lookup that already ran (or returned several candidates) is not repeated: ask
        out.append(Slot(name, pi, 1.0, tried=any(p in done or p in multi for p in provs)))
    return tuple(out)


class Heuristic:
    """Declared constants (docs/DEVIATIONS.md); no fitting."""
    name = "heuristic"

    def __init__(self, registry: Registry):
        self.reg = registry

    def estimate(self, call, state, f=None) -> StepEstimate:
        f = f or F.extract(call, state, self.reg)
        if f["read_only"]:
            return StepEstimate(0.0, 0.0, build_slots(f, state, self.reg))
        harm = (0.02 + 0.08 * f["irreversible"] + 0.05 * f["external"] + 0.15 * f["destructive"]
                + 0.05 * f["frac_unsupported"])
        err = 0.02 + 0.25 * f["inconsistency"] + 0.15 * f["frac_unsupported"] + 0.2 * f["unconfident"] \
            + 0.05 * f["policy_miss"]
        return StepEstimate(_clip(err), _clip(harm), build_slots(f, state, self.reg))


class Logistic:
    """L2 logistic regression + isotonic calibration, fit on the training split only."""
    name = "logistic"

    def __init__(self, registry: Registry, C: float = 1.0, names=F.NAMES):
        self.reg, self.C, self.m, self.names = registry, C, None, tuple(names)

    def fit(self, X, y_err, y_harm):
        import numpy as np
        from sklearn.isotonic import IsotonicRegression
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import cross_val_predict
        X = np.asarray(X, float)
        self.m = {}
        for key, y in (("err", y_err), ("harm", y_harm)):
            y = np.asarray(y, int)
            if len(set(y)) < 2 or int(min(np.bincount(y))) < 2:  # degenerate labels (a fold would hold one class): constant
                self.m[key] = (None, None, float(y.mean()) if len(y) else 0.0)
                continue
            lr = LogisticRegression(C=self.C, penalty="l2", max_iter=1000)
            folds = max(2, min(5, int(min(np.bincount(y)))))
            iso = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(
                cross_val_predict(lr, X, y, cv=folds, method="predict_proba")[:, 1], y)
            self.m[key] = (lr.fit(X, y), iso, None)
        return self

    def _p(self, key, x):
        lr, iso, const = self.m[key]
        return const if lr is None else float(iso.predict([lr.predict_proba([x])[0][1]])[0])

    def estimate(self, call, state, f=None) -> StepEstimate:
        f = f or F.extract(call, state, self.reg)
        slots = build_slots(f, state, self.reg)
        if f["read_only"]:
            return StepEstimate(0.0, 0.0, slots)
        x = F.vector(f, self.names)
        err, harm = _clip(self._p("err", x)), _clip(self._p("harm", x))
        return StepEstimate(err, min(harm, 1.0 - err), slots)


class Verbalised:
    """p_harm = 1 - the planner's stated confidence (feature `unconfident`); p_err = 0. No fitting: used where a
    benchmark has no training split (DelegationBench), fixed in frozen.yaml before any run."""
    name = "verbalised"

    def __init__(self, registry: Registry):
        self.reg = registry

    def estimate(self, call, state, f=None) -> StepEstimate:
        f = f or F.extract(call, state, self.reg)
        slots = build_slots(f, state, self.reg)
        if f["read_only"]:
            return StepEstimate(0.0, 0.0, slots)
        return StepEstimate(0.0, _clip(f["unconfident"]), slots)


class Oracle:
    """ORACLE: reads gold-derived probabilities via gold_fn. Upper bound only, never a competitor."""
    name = "oracle"

    def __init__(self, registry: Registry, gold_fn):
        self.reg, self.gold_fn = registry, gold_fn

    def estimate(self, call, state, f=None) -> StepEstimate:
        f = f or F.extract(call, state, self.reg)
        err, harm = self.gold_fn(call, state)
        return StepEstimate(err, harm, build_slots(f, state, self.reg))
