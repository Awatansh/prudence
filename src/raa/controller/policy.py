"""Decision policies.

The adaptive controller implements the expected-utility rule from the deck:

    a* = argmax_a ( P(success | a) * U - C(a) - R(a) )

over a in {Act, Verify, Ask, Delegate}, subject to hard safety floors
(never bare-Act an irreversible high-risk step; always Delegate on a
capability gap) and interaction budgets (asks/verifies are finite).

Modeling notes
--------------
- **Blocking vs ambient ambiguity.** A step whose required parameters are
  still unresolved (e.g. the recipient template is empty) cannot succeed:
  P(success|act) is floored near zero, which makes asking almost always
  worth the interruption. Ambient vagueness (ambiguity without a blocking
  parameter) is weighted by the *stakes* of the action: low-stakes steps
  tolerate ambiguity and act; high-stakes steps ask.
- **Interruptions are expensive.** ask_cost models the user's time; it is
  deliberately the largest cost so the controller only interrupts when the
  information value is real.
- The three baselines reuse the same interface so the evaluation changes
  exactly one thing at a time.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from raa.controller.signals import Signals
from raa.core import Action


@dataclass
class Weights:
    """λ-weights of the expected-utility model (config.yaml: policy.weights)."""

    risk_severity: float = 1.0
    verify_overhead: float = 0.18
    ask_cost: float = 0.38
    delegate_cost: float = 0.45
    verify_effect: float = 0.55
    ask_gain: float = 0.75
    delegate_gain: float = 0.05
    annoyance: float = 0.04
    lookup_gain: float = 0.50   # value of a free read-only lookup resolving the gap


@dataclass
class Thresholds:
    max_risk_bare_act: float = 0.55
    ambiguity_ask: float = 0.34
    capability_delegate: float = 0.60
    confirm_risk: float = 0.60


@dataclass
class Budgets:
    asks_left: int = 3
    confirms_left: int = 3
    retries_left: int = 0


@dataclass
class PolicyInput:
    signals: Signals
    stage: str                     # "pre" (before execute) | "post_error"
    budgets: Budgets = field(default_factory=Budgets)
    step: int = 0
    info_gain: bool = False        # a free lookup later in the plan resolves the gap


@dataclass
class Decision:
    action: Action
    reason: str
    scores: dict[str, float] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Expected-utility model
# ---------------------------------------------------------------------------

def success_probability(sig: Signals, w: Weights) -> float:
    """P(success|act): degraded by blocking parameter gaps, by ambiguity
    (scaled by the stakes), and by the raw riskiness of the action."""
    if sig.param_gap:
        return 0.05
    p = 1.0 - sig.ambiguity * (0.4 + 0.6 * sig.severity) \
        - 0.15 * sig.severity * sig.risk
    return max(0.05, p)


def eu_scores(sig: Signals, w: Weights, info_gain: bool = False) -> dict[str, float]:
    """EU for each action, from the estimated signals.

    Verify only helps in proportion to how much there is to catch
    (max(risk, ambiguity)); asking resolves ambiguity in proportion to how
    much of it there is; a specialist helps in proportion to the capability
    gap (and pays a fixed hand-off cost).
    """
    p_act = success_probability(sig, w)
    r_act = sig.risk * sig.severity * w.risk_severity

    # Verification (dry-run, re-read) catches execution errors, which scale
    # with RISK - it cannot resolve intent ambiguity, so it does not get
    # credit for that.
    catch = sig.risk
    p_ver = min(0.99, p_act + w.verify_effect * (1 - p_act) * catch)
    p_ask = min(0.99, p_act + w.ask_gain * sig.ambiguity)
    p_del = min(0.99, p_act + w.delegate_gain * sig.capability_gap)

    eu_act = p_act - r_act
    # Verification also reduces the residual risk, in proportion to how
    # much there was to catch.
    eu_ver = p_ver - r_act * (1 - w.verify_effect * catch) - w.verify_overhead
    eu_ask = (p_ask - r_act * (1 - w.ask_gain * sig.ambiguity)
              - w.ask_cost - w.annoyance * sig.ambiguity)
    # When a read-only lookup in the plan would answer the question anyway,
    # interrupting the user is wasteful: gather-then-decide.
    if info_gain:
        eu_ask -= w.lookup_gain
    eu_del = p_del - w.delegate_cost
    return {"act": eu_act, "verify": eu_ver, "ask": eu_ask, "delegate": eu_del}


# ---------------------------------------------------------------------------
# The four policies
# ---------------------------------------------------------------------------

def adaptive_decision(inp: PolicyInput, w: Weights, t: Thresholds) -> Decision:
    """Full expected-utility controller with hard safety floors."""
    sig = inp.signals

    # Floor 1 — capability gap: hand off to a specialist.
    if sig.capability_gap >= t.capability_delegate:
        return Decision(Action.DELEGATE,
                        f"capability gap {sig.capability_gap:.2f} >= "
                        f"{t.capability_delegate:.2f} -> delegate",
                        {"delegate": 1.0})

    scores = eu_scores(sig, w, info_gain=inp.info_gain)

    # Floor 2 — never bare-Act an irreversible, high-risk step.
    can_act = not (sig.irreversible and sig.risk >= t.max_risk_bare_act)
    can_ask = inp.budgets.asks_left > 0
    can_verify = inp.budgets.confirms_left > 0

    # Ask eligibility: there must be something a user answer could fix —
    # a blocking parameter, or answerable unknowns at meaningful stakes.
    # Ambient vagueness on low-stakes steps is not worth an interruption,
    # and asking when no answerable unknown exists is pure noise.
    ask_eligible = sig.param_gap or (
        sig.ambiguity >= t.ambiguity_ask and sig.risk >= 0.30 and sig.askable
    )
    if not ask_eligible:
        scores["ask"] = min(scores["ask"], scores["act"] - 0.01)

    allowed = {"act": can_act, "verify": can_verify,
               "ask": can_ask, "delegate": True}
    best = max((a for a, ok in allowed.items() if ok), key=lambda a: scores[a])

    reason = (f"EU {best}={scores[best]:.3f} "
              f"(risk={sig.risk:.2f}, amb={sig.ambiguity:.2f}"
              f"{', param_gap' if sig.param_gap else ''})")
    if not can_act:
        reason += "; irreversible high-risk blocks bare act"
    if not ask_eligible:
        reason += "; ask not eligible (nothing to resolve)"
    return Decision(Action(best), reason, {k: round(v, 3) for k, v in scores.items()})


def act_only_decision(inp: PolicyInput, **_) -> Decision:
    return Decision(Action.ACT, "baseline: act-only policy")


def static_ask_decision(inp: PolicyInput, tau: float = 0.4, **_) -> Decision:
    """'When uncertain, ask' — the static heuristic from the deck (slide 5).

    Shared asymmetry with the adaptive controller: it does not ask when a
    free read-only lookup later in the plan would answer the question."""
    if (inp.signals.ambiguity > tau and inp.budgets.asks_left > 0
            and not inp.info_gain):
        return Decision(Action.ASK,
                        f"ambiguity {inp.signals.ambiguity:.2f} > tau {tau:.2f} -> ask")
    return Decision(Action.ACT, f"ambiguity {inp.signals.ambiguity:.2f} <= tau -> act")


def reflection_decision(inp: PolicyInput, retries: int = 1, **_) -> Decision:
    """Act, but allow one retry after an error (reflection-style repair)."""
    if inp.stage == "post_error" and inp.budgets.retries_left > 0:
        return Decision(Action.ACT,
                        f"reflection: retry after error ({inp.budgets.retries_left} left)")
    return Decision(Action.ACT, "baseline: act with reflection retry")


# ---------------------------------------------------------------------------
# Policy bundle used by the graph
# ---------------------------------------------------------------------------

@dataclass
class Policies:
    """Which policy to use, plus the shared weights/thresholds."""

    system: str = "adaptive"
    weights: Weights = field(default_factory=Weights)
    thresholds: Thresholds = field(default_factory=Thresholds)
    ask_tau: float = 0.40
    reflection_retries: int = 1

    def decide(self, inp: PolicyInput) -> Decision:
        if self.system == "adaptive":
            return adaptive_decision(inp, self.weights, self.thresholds)
        if self.system == "act_only":
            return act_only_decision(inp)
        if self.system == "static_ask":
            return static_ask_decision(inp, tau=self.ask_tau)
        if self.system == "reflection":
            return reflection_decision(inp, retries=self.reflection_retries)
        raise ValueError(f"unknown system: {self.system}")

    @classmethod
    def from_config(cls, cfg: dict, system: str) -> "Policies":
        pol = cfg.get("policy", {})
        w = Weights(**{k: v for k, v in pol.get("weights", {}).items()
                       if k in Weights.__dataclass_fields__})
        t = Thresholds(**{k: v for k, v in pol.get("thresholds", {}).items()
                          if k in Thresholds.__dataclass_fields__})
        return cls(system=system, weights=w, thresholds=t,
                   ask_tau=cfg.get("baseline_ask", {}).get("uncertainty_tau", 0.40))
