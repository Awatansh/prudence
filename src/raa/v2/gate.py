"""gate(call, state) -> Decision (FR1, FR7). Pure Python, no network, no LLM; fails closed."""
from __future__ import annotations

import json
import time

from raa.v2 import features as F
from raa.v2 import policy as P
from raa.v2.types import Action, Decision, ObservableState, ProposedCall


class Gate:
    def __init__(self, registry, estimator, lam: float = 0.0, costs: P.Costs | None = None,
                 kappa: dict | None = None, log_path: str | None = None):
        self.reg, self.est, self.lam = registry, estimator, lam
        self.costs, self.kappa, self.log_path = costs or P.Costs(), kappa, log_path

    def __call__(self, call: ProposedCall, state: ObservableState) -> Decision:
        return self.gate(call, state)

    def gate(self, call: ProposedCall, state: ObservableState) -> Decision:
        t0, f, e = time.perf_counter(), None, None
        try:
            f = F.extract(call, state, self.reg)
            e = self.est.estimate(call, state, f)
            a, detail = P.decide(e, self.lam, self.costs, self.kappa)
            d = self._decision(call, a, detail, f, e)
        except Exception as ex:  # fail closed: a write is never executed on error
            ro = self.reg.get(call.tool).read_only
            d = Decision(Action.ACT if ro else Action.STOP, f"fail_closed:{type(ex).__name__}")
        if f is not None and f["read_only"] and not f["missing"]:
            d = Decision(Action.ACT, "read_only_passthrough", d.losses)  # reads need no gate
        self._log(call, f, e, d, (time.perf_counter() - t0) * 1000)
        return d

    def _decision(self, call, a, detail, f, e) -> Decision:
        losses = detail.get("losses", {})
        if a is P.Action.LOOKUP:
            slot = e.missing[0]
            tool = self.reg.providers(_slot_type(slot.name))[0]  # read-only by construction
            return Decision(Action.LOOKUP, f"slot {slot.name}: p_found={slot.p_found:.2f}", losses,
                            lookup=ProposedCall(tool, {"query": slot.name}))
        if a is P.Action.ASK_INFO:
            slot = e.missing[0]
            return Decision(Action.ASK_INFO, f"slot {slot.name}: p_found={slot.p_found:.2f}", losses,
                            question=f"Which value should be used for '{slot.name}'?")
        q = f"Confirm {call.tool}({call.args})?" if a is P.Action.CONFIRM else ""
        return Decision(Action(a.value), detail.get("reason", "min_expected_loss"), losses, question=q)

    def _log(self, call, f, e, d, ms):
        if not self.log_path:
            return
        rec = {"tool": call.tool, "features": f,
               "estimate": None if e is None else {"p_err": e.p_err, "p_harm": e.p_harm,
                                                   "missing": [s.name for s in e.missing]},
               "losses": d.losses, "lambda": self.lam, "action": d.action.value, "reason": d.reason,
               "latency_ms": ms, "outcome": None}
        with open(self.log_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, default=str) + "\n")


def _slot_type(name):
    from raa.v2.registry import slot_type
    return slot_type(name)


class BudgetGate(Gate):
    """v2.2 gate (docs/NOVELTY.md, N2'): the v2 gate plus two interruption-aware rules.

    1. Risk-budget release: a write the cost rule would CONFIRM or CHECK is ACT-ed when its estimated p_harm is
       below tau. tau is the largest grid value whose calibration risk passes the same CRC bound as lambda
       (loss = unsafe commit on the episode, non-decreasing in tau), so the user's alpha is spent on removing
       questions instead of being left unused.
    2. Plan-level confirmation: the first CONFIRM in an episode asks the user about the remaining plan; later
       writes in the same episode are covered by that answer (the replay applies it), so a task costs at most one
       confirmation.
    """
    plan_confirm = True

    def __init__(self, *a, tau: float = 0.0, plan_confirm: bool = True, **k):
        super().__init__(*a, **k)
        self.tau, self.plan_confirm = tau, plan_confirm

    def gate(self, call, state):
        d = super().gate(call, state)
        if d.action in (Action.CONFIRM, Action.CHECK) and self.tau > 0:
            try:
                e = self.est.estimate(call, state, F.extract(call, state, self.reg))
            except Exception:  # fail closed: keep the cautious decision
                return d
            if not e.missing and e.p_harm < self.tau:
                return Decision(Action.ACT, f"risk_budget_release p_harm={e.p_harm:.3f}<tau={self.tau}", d.losses)
        return d
