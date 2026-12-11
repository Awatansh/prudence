"""Label-free signal estimator (PRD 12.4 M1): reads only the plan the planner
proposed and the facts already in the run context, never task labels.

shortcut: structural heuristic (unresolved plan params -> ambiguity, a
specialist step -> capability gap); replaced by the M3 logistic estimator.
"""

from __future__ import annotations

from raa.plan import unresolved_params

AMBIGUITY_BLOCKED = 0.85   # declared: a required argument is unresolved
AMBIGUITY_DEFAULT = 0.20   # declared: same default the v1 mock planner used
GAP_SPECIALIST = 0.80      # declared: the plan itself calls a specialist


def heuristic_inputs(remaining_plan: list, context: dict) -> tuple[float, float, list[str], bool]:
    """-> (ambiguity, capability_gap, missing, askable) from observables only."""
    missing: list[str] = []
    for step in remaining_plan:
        for m in unresolved_params(step, context):
            if m not in missing:
                missing.append(m)
    gap = GAP_SPECIALIST if any(
        isinstance(s, dict) and s.get("tool") == "specialist.resolve"
        for s in remaining_plan) else 0.0
    return (AMBIGUITY_BLOCKED if missing else AMBIGUITY_DEFAULT, gap,
            missing, bool(missing))
