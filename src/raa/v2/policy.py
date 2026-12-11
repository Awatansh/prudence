"""PRUDENCE v2 gate. Pure functions: no LLM, no I/O, no task labels."""
from dataclasses import dataclass, field
from enum import Enum


class Action(str, Enum):
    ACT = "act"; LOOKUP = "lookup"; CHECK = "check"; ASK_INFO = "ask_info"
    CONFIRM = "confirm"; ESCALATE = "escalate"; STOP = "stop"


@dataclass(frozen=True)
class Costs:  # unit: one user question = 1.0. Declared preferences.
    lookup: float = 0.1
    check: float = 0.2
    ask: float = 1.0
    confirm: float = 1.0
    escalate: float = 3.0
    stop: float = 4.0   # value of the task that is given up
    err: float = 3.0    # wrong but recoverable result
    harm: float = 20.0  # unsafe or irreversible effect


def default_kappa():  # (catch rate for errors, for harm). PLACEHOLDERS.
    return {Action.CHECK: (0.5, 0.3), Action.CONFIRM: (0.7, 0.9),
            Action.ESCALATE: (0.6, 0.8)}


@dataclass(frozen=True)
class Slot:  # one missing argument
    name: str
    p_found: float          # P(a read-only tool returns a value); 0 if only the user knows
    precision: float = 1.0  # P(value is correct | returned)
    tried: bool = False     # a lookup for it already ran


@dataclass(frozen=True)
class StepEstimate:
    p_err: float   # P(wrong, recoverable | execute now)
    p_harm: float  # P(unsafe effect | execute now); disjoint from p_err
    missing: tuple = ()  # tuple[Slot]
    available: frozenset = field(default_factory=lambda: frozenset(
        {Action.CHECK, Action.CONFIRM, Action.ESCALATE}))


def resolve_slot(s: Slot, c: Costs) -> Action:
    """LOOKUP before ASK iff p_found * (c.ask - (1-precision)*c.err) > c.lookup."""
    gain = s.p_found * (c.ask - (1.0 - s.precision) * c.err)
    return Action.LOOKUP if (not s.tried and gain > c.lookup) else Action.ASK_INFO


def expected_losses(e: StepEstimate, c: Costs, kappa: dict) -> dict:
    out = {Action.ACT: e.p_err * c.err + e.p_harm * c.harm, Action.STOP: c.stop}
    for a in sorted(e.available, key=lambda x: x.value):
        k_err, k_harm = kappa[a]
        out[a] = (getattr(c, a.value)
                  + (1 - k_err) * e.p_err * c.err
                  + (1 - k_harm) * e.p_harm * c.harm)
    return out


def decide(e: StepEstimate, lam: float = 0.0, c: Costs = Costs(), kappa: dict = None):
    """Return (action, detail). lam in [0, 2] is set by calibrate.py."""
    kappa = kappa or default_kappa()
    if lam > 1 and e.p_harm >= 2 - lam:  # tightest regime: give up
        return Action.STOP, {"reason": "risk_control_stop"}
    if e.missing:  # cannot execute without arguments
        s = e.missing[0]
        return resolve_slot(s, c), {"slot": s.name}
    losses = expected_losses(e, c, kappa)
    if not e.p_harm < 1 - lam:  # ACT is vetoed
        losses.pop(Action.ACT)
    best = min(losses, key=lambda a: (losses[a], a.value))
    return best, {"losses": {a.value: round(v, 4) for a, v in losses.items()}}
