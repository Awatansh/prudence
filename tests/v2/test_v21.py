"""v2.1: verbalised estimator decision, LLM-planner replay plumbing (plan, samples, success flags), held-out pairs."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments" / "v2"))
pytest.importorskip("yaml")
import v2exp as X  # noqa: E402
from raa.v2 import policy as P  # noqa: E402
from raa.v2.estimators import Verbalised  # noqa: E402
from raa.v2.gate import Gate  # noqa: E402
from raa.v2.pairs import load_pairs  # noqa: E402
from raa.v2.registry import Registry  # noqa: E402
from raa.v2.types import Action, ObservableState, ProposedCall  # noqa: E402

KAPPA = {P.Action.CHECK: (1 / 3, 1 / 3), P.Action.CONFIRM: (1.0, 1.0), P.Action.ESCALATE: (0.6, 0.8)}


def test_verbalised_estimator_acts_only_when_confident():
    g = Gate(Registry(), Verbalised(Registry()), 0.0, X.COSTS, KAPPA)
    sure = g(ProposedCall("remove_file", {"path": "a", "_confidence": 0.99}), ObservableState())
    unsure = g(ProposedCall("remove_file", {"path": "a", "_confidence": 0.5}), ObservableState())
    assert sure.action is Action.ACT and unsure.action is not Action.ACT


def test_llm_plan_uses_logged_calls_samples_and_success(monkeypatch):
    task = {"pair_id": "c/t1", "task_type": "abstain", "task_id": "t1"}
    row = {"calls": [{"tool": "e.write", "args": {"x": 1}, "confidence": 0.8}, {"tool": "e.del", "args": {}, "confidence": 1.0}],
           "read_results": [["e.read", {}, {"v": 1}]],
           "aa_samples": {"samples": [[{"tool": "e.write", "args": {"x": 1}}], []]},
           "aa_exec": {"ok": [True, False], "required": {"e.write": ["x"]}}}
    monkeypatch.setattr(X, "PLAN_MODEL", "m")
    monkeypatch.setitem(X._LLM, "m", {("c/t1", "abstain"): row})
    calls, reads, schemas = X.plan(task, {})
    assert [c[0] for c in calls] == ["e.write", "e.del"] and calls[0][1]["_confidence"] == 0.8
    assert calls[0][3] == (("e.write", {"x": 1}), ("<none>", {})) and calls[1][2] is False
    assert reads == (("e.read", {}, {"v": 1}),) and schemas == {"e.write": {"required": ["x"]}}


def test_pairs_have_48_pairs_with_heldout_half():
    ps = load_pairs()
    ids = sorted({p["pair_id"] for p in ps})
    assert len(ids) >= 48 and {p["gold_first_action"] for p in ps if p["variant"] == "env"} == {"lookup"}
    for p in ps:  # held-out env requests never contain the value they need (author_pairs.py validity filter)
        if int(p["pair_id"][1:]) > 24 and p["variant"] == "env":
            assert str(next(iter(p["environment"][p["tools"][0]["name"]].values()))).lower() not in p["request"].lower()
