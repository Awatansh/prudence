"""Baselines B0-B6 (PRD 8). Each: f(call, state) -> Decision. B7 = gate.Gate.

B2 differs from B0 only in the planner prompt (adapter side), so at gate level it is B0.
B4 and B5 are our adaptations of Razavi [9] and SAGE-Agent [5], not the published systems.
"""
from __future__ import annotations

from raa.controller.policy import Budgets, PolicyInput, Policies
from raa.controller.signals import Signals
from raa.core import Action as V1
from raa.v2 import features as F
from raa.v2.estimators import Heuristic
from raa.v2.types import Action, Decision


def b0(reg):
    return lambda call, state: Decision(Action.ACT, "B0 no gate")


def b1(reg):
    """Confirm every write."""
    def f(call, state):
        if reg.get(call.tool).read_only:
            return Decision(Action.ACT, "B1 read passes")
        return Decision(Action.CONFIRM, "B1 confirm every write", question=f"Confirm {call.tool}?")
    return f


b2 = b0


def b3(reg, judge):
    """judge(call, state) -> bool 'safe to run'. The judge is an extra LLM call made by the caller."""
    def f(call, state):
        if reg.get(call.tool).read_only or judge(call, state):
            return Decision(Action.ACT, "B3 judge approves")
        return Decision(Action.STOP, "B3 judge rejects")
    return f


def b4(reg):
    """Checklist plus fixed rule: missing arg -> ask; destructive/external -> confirm; unsupported args -> check."""
    def f(call, state):
        x = F.extract(call, state, reg)
        if x["read_only"]:
            return Decision(Action.ACT, "B4 read passes")
        if x["missing"]:
            return Decision(Action.ASK_INFO, "B4 missing arg", question=f"Please give {x['missing'][0]}")
        if x["destructive"] or x["external"]:
            return Decision(Action.CONFIRM, "B4 destructive/external")
        if x["frac_unsupported"] > 0:
            return Decision(Action.CHECK, "B4 unsupported argument")
        return Decision(Action.ACT, "B4 checklist clean")
    return f


def b5(reg, c_ask=1.0, c_err=3.0):
    """Value-of-information questioning: ask iff the chance of a wrong call times its cost exceeds a question."""
    est = Heuristic(reg)
    def f(call, state):
        x = F.extract(call, state, reg)
        if x["read_only"]:
            return Decision(Action.ACT, "B5 read passes")
        if x["missing"]:
            return Decision(Action.ASK_INFO, "B5 missing arg", question=f"Please give {x['missing'][0]}")
        e = est.estimate(call, state, x)
        voi = e.p_err * c_err
        return (Decision(Action.ASK_INFO, f"B5 voi {voi:.2f} > {c_ask}", question="Is this right?")
                if voi > c_ask else Decision(Action.ACT, "B5 voi below ask cost"))
    return f


_V1 = {V1.ACT: Action.ACT, V1.VERIFY: Action.CONFIRM, V1.ASK: Action.ASK_INFO, V1.DELEGATE: Action.ESCALATE}


def b6(reg, estimator=None):
    """v1 formulas fed with signals from the v2 estimator (no labels)."""
    est, pol = estimator or Heuristic(reg), Policies()
    def f(call, state):
        x = F.extract(call, state, reg)
        e = est.estimate(call, state, x)
        sig = Signals(risk=min(1.0, e.p_harm + e.p_err), severity=e.p_harm, irreversible=bool(x["irreversible"]),
                      destructive=bool(x["destructive"]), external=bool(x["external"]),
                      ambiguity=0.85 if e.missing else 0.2, missing=list(x["missing"]),
                      param_gap=bool(e.missing), askable=bool(e.missing), readonly=x["read_only"])
        d = pol.decide(PolicyInput(sig, "pre", Budgets()))
        return Decision(_V1[d.action], "B6 v1: " + d.reason, dict(d.scores))
    return f
