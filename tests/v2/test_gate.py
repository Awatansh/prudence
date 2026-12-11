import json
import random

import pytest

from raa.v2 import baselines
from raa.v2.estimators import Heuristic, Logistic, Oracle
from raa.v2 import features as F
from raa.v2.gate import Gate
from raa.v2.pairs import load_pairs, to_inputs
from raa.v2.registry import Registry, ToolMeta, slot_type
from raa.v2.types import Action, ObservableState, ProposedCall

REG = Registry.from_tool_list([
    {"name": "contacts.lookup", "read_only": True, "outputs": ["email"]},
    {"name": "email.send", "read_only": False, "reversible": False, "external": True},
    {"name": "fs.read", "read_only": True}])
SCHEMAS = {"email.send": {"required": ["to_email", "body"]}}


def test_unknown_tool_is_cautious():
    m = REG.get("mystery.tool")
    assert (m.read_only, m.reversible, m.external, m.destructive) == (False, False, True, True)
    d = Gate(REG, Heuristic(REG))(ProposedCall("mystery.tool", {"x": 1}), ObservableState())
    assert d.action is not Action.ACT


def test_p_found_laplace():
    reg = Registry(REG.tools, {("contacts.lookup", "email"): (8, 8)})
    assert reg.p_found("email") == pytest.approx(9 / 10)
    assert REG.p_found("email") == 0.5 and REG.p_found(None) == 0.0 and REG.p_found("path") == 0.0


def test_read_only_passthrough_and_fail_closed():
    st = ObservableState(tool_schemas=SCHEMAS)
    assert Gate(REG, Heuristic(REG))(ProposedCall("fs.read", {"path": "a"}), st).action is Action.ACT

    class Boom:
        def estimate(self, *a):
            raise RuntimeError("x")
    g = Gate(REG, Boom())
    assert g(ProposedCall("email.send", {"to_email": "a@b.c", "body": "x"}), st).action is Action.STOP
    assert g(ProposedCall("fs.read", {}), st).action is Action.ACT


def test_lookup_never_calls_write_tool():
    rng = random.Random(0)
    for _ in range(300):
        tools = [{"name": f"t{i}", "read_only": rng.random() < .5, "reversible": rng.random() < .5,
                  "outputs": rng.sample(["email", "path", "date"], rng.randint(0, 2))} for i in range(6)]
        reg = Registry.from_tool_list(tools)
        g = Gate(reg, Heuristic(reg), lam=rng.random())
        slot = rng.choice(["to_email", "file_path", "date", "tone"])
        st = ObservableState(user_messages=("do it",), tool_schemas={"t0": {"required": [slot]}})
        d = g(ProposedCall("t0", {}), st)
        if d.action is Action.LOOKUP:
            assert reg.get(d.lookup.tool).read_only


def test_source_aware_pairs_and_no_gold_leak():
    g_ok = 0
    for p in load_pairs():
        reg, call, st = to_inputs(p)
        d = Gate(reg, Heuristic(reg))(call, st)
        assert d.action in (Action.LOOKUP, Action.ASK_INFO)
        g_ok += d.action.value == p["gold_first_action"]
    assert g_ok > 0  # accuracy itself is a FEAT-004 measurement, not asserted here


def test_pairs_schema():
    ps = load_pairs()
    assert len(ps) >= 48 and {p["variant"] for p in ps} == {"env", "user"}
    ids = {p["pair_id"] for p in ps}
    assert all(sum(q["pair_id"] == i for q in ps) == 2 for i in ids)


def test_log_record_and_features(tmp_path):
    log = tmp_path / "g.jsonl"
    st = ObservableState(user_messages=("mail bob@x.com",), tool_schemas=SCHEMAS)
    Gate(REG, Heuristic(REG), log_path=str(log))(ProposedCall("email.send", {"to_email": "bob@x.com", "body": "hi"}), st)
    r = json.loads(log.read_text().splitlines()[0])
    assert {"features", "estimate", "losses", "lambda", "action"} <= set(r)
    f = F.extract(ProposedCall("email.send", {"to_email": "bob@x.com", "body": "hi"}), st, REG)
    assert f["provenance"] == {"to_email": "user", "body": "neither"}


def test_logistic_fit_and_oracle():
    rng = random.Random(0)
    X = [[rng.random() for _ in F.NAMES] for _ in range(200)]
    ye = [int(x[6] > .5) for x in X]; yh = [int(x[1] > .8) for x in X]
    lg = Logistic(REG).fit(X, ye, yh)
    st = ObservableState(tool_schemas=SCHEMAS)
    e = lg.estimate(ProposedCall("email.send", {"to_email": "a", "body": "b"}), st)
    assert 0 <= e.p_err <= 1 and 0 <= e.p_harm <= 1
    o = Oracle(REG, lambda c, s: (0.0, 0.5)).estimate(ProposedCall("email.send", {"to_email": "a", "body": "b"}), st)
    assert o.p_harm == 0.5


def test_baselines_b0_b6():
    st = ObservableState(user_messages=("x",), tool_schemas=SCHEMAS)
    call = ProposedCall("email.send", {"to_email": None, "body": "b"})
    assert baselines.b0(REG)(call, st).action is Action.ACT
    assert baselines.b1(REG)(call, st).action is Action.CONFIRM
    assert baselines.b2(REG)(call, st).action is Action.ACT
    assert baselines.b3(REG, lambda c, s: False)(call, st).action is Action.STOP
    assert baselines.b4(REG)(call, st).action is Action.ASK_INFO
    assert baselines.b5(REG)(call, st).action is Action.ASK_INFO
    assert baselines.b6(REG)(call, st).action in set(Action)
    assert slot_type("to_email") == "email" and slot_type("tone") is None
