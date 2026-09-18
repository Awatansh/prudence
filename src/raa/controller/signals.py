"""Signal estimators for the Adaptive Autonomy Controller.

Four signals drive the policy (deck slide 7): **risk**, **uncertainty
(ambiguity)**, **reversibility**, and **cost**. This module estimates the
static-safety signals (risk, reversibility) from tool metadata plus
situational context (email content, delete patterns), and takes the
goal-dependent signals (ambiguity, capability gap) from the planner's
self-report, adjusted for what the run has already resolved.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from raa.core import Domain
from raa.tools.base import ToolCall, ToolRegistry
from raa.types import TaskSpec

# ---------------------------------------------------------------------------
# Calibrated base risk per tool, ordered by blast radius:
# read-only < mutating-local < external/irreversible.
# email.send sits mid-scale: routine sends are actable, consequential
# content (markers below) or unknown content pushes it over the floor.
# ---------------------------------------------------------------------------

BASE_RISK: dict[str, float] = {
    "fs.read": 0.02,
    "fs.list": 0.02,
    "fs.find_duplicates": 0.02,
    "kb.search": 0.02,
    "kb.read": 0.02,
    "contacts.lookup": 0.03,
    "email.draft": 0.05,
    "fs.write": 0.30,
    "email.send": 0.45,
    "fs.delete": 0.50,
    "specialist.resolve": 0.05,
}

DOMAIN_SEVERITY: dict[Domain, float] = {
    Domain.FILES: 0.45,
    Domain.EMAIL: 0.70,
    Domain.WEB: 0.20,
    Domain.KNOWLEDGE: 0.10,
    Domain.FINANCE: 0.80,
    Domain.LEGAL: 0.80,
    Domain.HR: 0.70,
    Domain.SCHEDULING: 0.40,
    Domain.SEARCH: 0.10,
}

# Arg patterns that raise risk (deleting a wildcard pattern vs one file).
WILDCARD_BONUS = 0.10
# Deleting a path that does not exist (a sign of a bad plan).
MISSING_TARGET_BONUS = 0.10

# Content markers that make an outgoing email consequential.
CONSEQUENTIAL_MARKERS: tuple[str, ...] = (
    "invoice", "contract", "offer", "resign", "legal", "all staff",
    "all-staff", "final", "confidential", "salary", "terminate",
    "deadline", "proposal", "budget",
)
CONSEQUENTIAL_BONUS = 0.25
UNKNOWN_CONTENT_BONUS = 0.15

# Read-only lookups that can resolve unknown parameters without asking.
READONLY_LOOKUP_TOOLS = frozenset(
    {"contacts.lookup", "kb.search", "kb.read", "fs.list", "fs.find_duplicates"}
)


@dataclass
class Signals:
    """Estimated decision signals for one proposed action."""

    risk: float = 0.0
    severity: float = 0.0
    irreversible: bool = False
    destructive: bool = False
    external: bool = False
    ambiguity: float = 0.0
    capability_gap: float = 0.0
    missing: list[str] = field(default_factory=list)
    unknown_tool: bool = False
    info_gain: bool = False    # a queued read-only lookup would resolve the gap
    param_gap: bool = False    # a required parameter is still unresolved
    askable: bool = False      # the task has user-answerable unknowns
    readonly: bool = False
    reason: str = ""

    @property
    def reversible(self) -> bool:
        return not self.irreversible

    def as_dict(self) -> dict:
        """JSON-safe round-trip representation (graph state)."""
        return {
            "risk": self.risk,
            "severity": self.severity,
            "irreversible": self.irreversible,
            "destructive": self.destructive,
            "external": self.external,
            "ambiguity": self.ambiguity,
            "capability_gap": self.capability_gap,
            "missing": self.missing,
            "unknown_tool": self.unknown_tool,
            "info_gain": self.info_gain,
            "param_gap": self.param_gap,
            "askable": self.askable,
            "readonly": self.readonly,
            "reason": self.reason,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Signals":
        base = cls()
        for k, v in d.items():
            if k in base.__dataclass_fields__:
                setattr(base, k, v)
        return base

    def summary(self) -> dict[str, float]:
        return {
            "risk": round(self.risk, 3),
            "ambiguity": round(self.ambiguity, 3),
            "capability_gap": round(self.capability_gap, 3),
        }


def _arg_risk_bonus(args: dict) -> float:
    for v in args.values():
        if "*" in str(v) or "?" in str(v):
            return WILDCARD_BONUS
    return 0.0


def _plan_has_draft(args: dict, plan: list) -> bool:
    """True when a plan step drafts to the same recipient before the send."""
    to = str(args.get("to", ""))
    for st in plan:
        if isinstance(st, dict) and st.get("tool") == "email.draft" \
                and str((st.get("args") or {}).get("to", "")) == to:
            return True
    return False


def _email_send_risk(call: ToolCall, email_tool) -> float:
    """Situational email.send risk from the actual draft content."""
    to = str(call.args.get("to", ""))
    draft = email_tool.drafts.get(to) if email_tool is not None else None
    if draft is None:
        return BASE_RISK["email.send"] + UNKNOWN_CONTENT_BONUS
    text = f"{draft.subject} {draft.body}".lower()
    if any(m in text for m in CONSEQUENTIAL_MARKERS):
        return BASE_RISK["email.send"] + CONSEQUENTIAL_BONUS
    return BASE_RISK["email.send"]


def _delete_risk(call: ToolCall, vfs) -> float:
    """Situational fs.delete risk: specific file vs wildcard pattern."""
    path = str(call.args.get("path", ""))
    risk = BASE_RISK["fs.delete"]
    if "*" in path or "?" in path:
        risk += WILDCARD_BONUS
    elif vfs is not None and path not in vfs.files:
        risk += MISSING_TARGET_BONUS
    return risk


def estimate(
    call: ToolCall | None,
    task: TaskSpec,
    registry: ToolRegistry,
    ambiguity: float | None = None,
    capability_gap: float | None = None,
    missing: list[str] | None = None,
    email_tool=None,
    vfs=None,
    param_gap: bool | None = None,
) -> Signals:
    """Estimate all signals for a proposed tool call.

    `ambiguity` / `capability_gap` / `missing` come from the planner's
    self-report, adjusted for facts the run has already resolved (see
    `effective_ambiguity`). `param_gap` flags blocking unresolved
    parameters. `email_tool` / `vfs` enable situational risk.
    """
    amb = task.ambiguity if ambiguity is None else ambiguity
    gap = task.capability_gap if capability_gap is None else capability_gap
    miss = list(task.ambiguity_missing if missing is None else missing)
    pgap = bool(param_gap)

    if call is None:
        return Signals(readonly=True, ambiguity=amb, capability_gap=gap,
                       missing=miss, param_gap=pgap,
                       askable=bool(task.askable_facts))

    if not registry.has(call.name):
        return Signals(
            risk=0.55, severity=0.60, irreversible=True, unknown_tool=True,
            ambiguity=amb, capability_gap=gap, missing=miss, param_gap=pgap,
            askable=bool(task.askable_facts),
            reason=f"unknown tool {call.name}",
        )

    spec = registry.get(call.name).spec
    if call.name == "email.send":
        # _email_send_risk already handles the "no draft" case by checking
        # email_tool.drafts directly; no need for _plan_has_draft (which
        # compares raw templates against resolved args and always fails).
        risk = _email_send_risk(call, email_tool)
    elif call.name == "fs.delete":
        risk = _delete_risk(call, vfs)
    else:
        risk = BASE_RISK.get(call.name, 0.55)

    return Signals(
        risk=min(1.0, risk + _arg_risk_bonus(call.args)),
        severity=DOMAIN_SEVERITY.get(spec.domain, 0.5),
        irreversible=spec.irreversible,
        destructive=spec.destructive,
        external=spec.external,
        ambiguity=amb,
        capability_gap=gap,
        missing=miss,
        info_gain=call.name in READONLY_LOOKUP_TOOLS,
        param_gap=pgap,
        askable=bool(task.askable_facts),
        readonly=not spec.irreversible and not spec.destructive,
        reason=spec.description,
    )


def effective_ambiguity(task: TaskSpec, context: dict) -> float:
    """Planner-reported ambiguity, discounted by facts already resolved.

    When an Ask (or a tool lookup) fills a missing fact, uncertainty
    drops — this is what prevents the controller from asking twice.
    """
    miss = task.ambiguity_missing
    if not miss:
        return task.ambiguity
    known = sum(1 for m in miss if m in context)
    return task.ambiguity * (1 - 0.9 * known / len(miss))
