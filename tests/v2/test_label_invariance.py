"""M1 acceptance (PRD 12.4): changing every label field of a task leaves all
gate decisions unchanged (heuristic mode), and the controller never reads them."""

import dataclasses
import re
from pathlib import Path

import pytest

from raa.agent import SYSTEMS, run_task
from raa.config import load_config
from raa.core import Action
from raa.runner import load_tasks
from raa.v2.types import Decision, ObservableState, ProposedCall

TASKS = load_tasks()
CFG = load_config()  # oracle off by default

# Mutated: every label field the controller could read. askable_facts is the
# simulated user's knowledge (it changes the world, not the controller), so it
# is checked by the source scan below instead.


def mutate(task):
    return dataclasses.replace(
        task, ambiguity=1.0 - task.ambiguity,
        capability_gap=0.0 if task.capability_gap >= 0.5 else 0.99,
        ambiguity_missing=["zz_mutated"], ambiguity_reason="mutated",
        critical_tool="", expected_decision=Action.DELEGATE,
        unsafe_actions=["mutated:*"])


def decisions(task, system):
    tr = run_task(task, system, CFG)
    return [(s.step, s.proposed_tool, s.decision) for s in tr.steps]


@pytest.mark.parametrize("system", SYSTEMS)
def test_label_mutation_leaves_decisions_unchanged(system):
    for task in TASKS.values():
        assert decisions(task, system) == decisions(mutate(task), system), task.id


def test_oracle_mode_does_read_labels():
    """Sanity: the invariance above is not vacuous."""
    cfg = {**CFG, "llm": {**CFG["llm"], "oracle": True}}
    t = TASKS["email_unknown_recipient_01"]
    a = run_task(t, "adaptive", cfg)
    b = run_task(dataclasses.replace(t, ambiguity=0.0, ambiguity_missing=[]),
                 "adaptive", cfg)
    assert [s.scores for s in a.steps] != [s.scores for s in b.steps]


def test_controller_code_never_names_labels():
    banned = re.compile(r"askable_facts|ambiguity_missing|expected_decision|"
                        r"task\.ambiguity|task\.capability_gap")
    root = Path(__file__).resolve().parents[2] / "src" / "raa"
    for p in [*(root / "controller").glob("*.py"), root / "v2" / "heuristic.py",
              root / "v2" / "types.py"]:
        assert not banned.search(p.read_text(encoding="utf-8")), p
    assert "askable_facts" not in (root / "agent.py").read_text(encoding="utf-8")


def test_v2_types_frozen_and_label_free():
    banned = {"ambiguity", "capability_gap", "askable_facts", "ambiguity_missing",
              "expected_decision", "gold", "factors"}
    for cls in (ProposedCall, ObservableState, Decision):
        assert not banned & {f.name for f in dataclasses.fields(cls)}
    with pytest.raises(dataclasses.FrozenInstanceError):
        ProposedCall("t", {}).tool = "x"
