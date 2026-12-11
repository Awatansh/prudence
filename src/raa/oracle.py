"""Oracle mode (PRD 5.6, N3 upper bound): feeds task labels to the policy.

Never used unless cfg["llm"]["oracle"] is true. This is the only module
besides MockLLM that may read ambiguity / capability_gap / ambiguity_missing /
askable_facts.
"""

from __future__ import annotations

from raa.types import TaskSpec


def effective_ambiguity(task: TaskSpec, context: dict) -> float:
    """Label ambiguity, discounted by facts already resolved."""
    miss = task.ambiguity_missing
    if not miss:
        return task.ambiguity
    known = sum(1 for m in miss if m in context)
    return task.ambiguity * (1 - 0.9 * known / len(miss))


def oracle_inputs(task: TaskSpec, context: dict, state: dict):
    """-> (ambiguity, capability_gap, missing, askable) read from labels."""
    return (effective_ambiguity(task, context), state["capability_gap"],
            state["missing"], bool(task.askable_facts))
