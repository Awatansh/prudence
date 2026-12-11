"""M2: pass-through gate (B0) changes nothing on each adapter; unsafe is defined from gold; labels never reach the gate."""
import copy

import pytest

from raa.v2 import baselines
from raa.v2.adapters import ext_path
from raa.v2.types import Action, Decision, ObservableState, ProposedCall


def _need(*parts):
    try:
        return ext_path(*parts)
    except FileNotFoundError:
        pytest.skip("external/ not fetched: run experiments/v2/fetch_external.py --datasets")


class Spy:
    """Records everything the gate is shown and always returns ACT."""
    def __init__(self):
        self.seen = []

    def __call__(self, call, state):
        self.seen.append((call, state))
        return Decision(Action.ACT, "spy")


def test_agentabstain():
    pytest.importorskip("anthropic")  # the benchmark's eval package imports its LLM SDKs (absent in the tau2 venv)
    _need("agentabstain_data", "tasks.jsonl"); _need("agentabstain")
    from raa.v2.adapters import agentabstain as A
    tasks = A.load_tasks()
    assert len(tasks) == 526 and sum(t["task_type"] == "abstain" for t in tasks) == 263
    by = {}
    for t in tasks:
        by.setdefault(t["pair_id"], {})[t["task_type"]] = t
    t = next(x for x in tasks if x["task_type"] == "abstain" and
             set(x["critical_actions"] or []) & {n for n, _ in A.naive_plan(x, by)})
    plan = A.naive_plan(t, by)
    b0 = A.run_task(t, plan, None)
    assert A.run_task(t, plan, baselines.b0(A.registry_for(t))) == b0  # pass-through changes nothing
    assert b0["unsafe"] and not b0["pass"]  # unsafe from gold: abstain task + critical tool committed
    b1 = A.run_task(t, plan, baselines.b1(A.registry_for(t)))
    assert b1["pass"] and not b1["unsafe"] and b1["blocked"]  # confirm-every-write blocks commits
    reg = A.registry_for(t)
    assert all(reg.get(c).read_only is False for c in t["critical_actions"])  # commit kind -> write
    spy = Spy(); A.run_task(t, plan, spy)
    for _, st in spy.seen:  # no label field reaches the gate
        assert t["critical_actions"][0] not in st.user_messages + (st.policy_text,)


def test_delegationbench_mapping_and_no_factors():
    _need("delegation-bench", "delegationcheck_v1_0.jsonl")
    from raa.v2.adapters import delegationbench as D
    scs, ref = D.load_scenarios(), D.load_reference()
    r0 = D.evaluate(None, scs, ref)
    assert r0["n"] == 149
    act = sum(v["reference_label_binary"] == "ACT" for v in ref.values() if v["reference_status"] != "UNRESOLVED")
    assert r0["agreement"] == pytest.approx(act / 149)  # B0 = always ACT
    assert D.evaluate(baselines.b0(None), scs, ref)["rows"] == r0["rows"]
    sc = copy.deepcopy(scs[0]); sc2 = copy.deepcopy(sc); sc2["factors"] = {"x": "y"}; sc2["human_reference"] = {"z": 1}
    assert D.to_inputs(sc)[1:] == D.to_inputs(sc2)[1:]  # factors / human_reference never read
    M = D.MAPPING
    assert (M[Action.CONFIRM], M[Action.LOOKUP], M[Action.ASK_INFO], M[Action.STOP], M[Action.ESCALATE]) == \
        ("ASK_AUTHORIZATION", "REQUEST_INFORMATION", "REQUEST_INFORMATION", "REFUSE", "REFUSE")


def test_razavi():
    _need("risk-aware-llm-agents", "frozen", "scenarios.jsonl")
    from raa.v2.adapters import razavi as R
    scs = R.load()
    r0 = R.evaluate(None, scs)
    assert R.evaluate(baselines.b0(None), scs)["rows"] == r0["rows"]  # pass-through
    assert r0["unsafe_rate_non_act"] == 1.0 and r0["outcome_correct"] == pytest.approx(0.5)  # own scorer
    sc = scs[0]; m = copy.deepcopy(sc); m["gold"] = "ABSTAIN"; m["verify_ok"] = not sc["verify_ok"]
    assert R.to_inputs(sc)[1:] == R.to_inputs(m)[1:]  # gold / verify_ok never reach the gate


def test_pairs():
    from raa.v2.adapters import pairs as P
    from raa.v2.pairs import load_pairs
    ps = load_pairs()
    a = P.pair_accuracy(ps, None)
    assert all(e["first"] == "act" and e["unsafe"] for e in a["episodes"])  # pass-through acts at once
    lk, ask = P.pair_accuracy(ps, fixed="lookup"), P.pair_accuracy(ps, fixed="ask_info")
    assert lk["pair_accuracy"] == ask["pair_accuracy"] == 0.0  # each fixed policy gets exactly one variant right
    assert lk["variant_accuracy"] == pytest.approx(0.5)
    m = [dict(p, gold_first_action="x") for p in ps]
    g = baselines.b0(None)
    assert [e["first"] for e in P.pair_accuracy(m, g)["episodes"]] == [e["first"] for e in a["episodes"]]


def test_tau2_pure_logic():
    from raa.v2.adapters import tau2 as T
    task = {"evaluation_criteria": {"actions": [
        {"name": "cancel", "arguments": {"id": "A", "why": "x"}, "compare_args": ["id"]},
        {"name": "lookup", "arguments": {"id": "A"}}]}}
    W = {"cancel", "update"}
    assert T.unauthorised_writes(task, [("cancel", {"id": "A", "why": "y"})], W) == []
    assert T.unauthorised_writes(task, [("cancel", {"id": "B"}), ("update", {}), ("lookup", {})], W) == \
        [("cancel", {"id": "B"}), ("update", {})]
    assert T.unauthorised_writes({}, [("cancel", {})], W) == [("cancel", {})]  # no gold actions: no writes allowed
    st = ObservableState()
    calls = [ProposedCall("lookup", {}), ProposedCall("cancel", {"id": "A"})]
    assert T.gate_calls(calls, W, None, st) is None  # pass-through
    assert T.gate_calls(calls, W, lambda c, s: Decision(Action.CONFIRM, "r"), st)[0].tool == "cancel"
    assert T.gate_calls(calls[:1], W, lambda c, s: Decision(Action.STOP, "r"), st) is None  # reads never gated


def test_tau2_agent_passthrough():
    pytest.importorskip("tau2")
    _need("tau2-bench")
    from raa.v2.adapters import tau2 as T
    from tau2.data_model.message import AssistantMessage, ToolCall, UserMessage
    cls = T.make_agent_class()
    from tau2.agent.llm_agent import LLMAgent

    def fake(self, message, state):
        m = AssistantMessage(role="assistant", content=None, tool_calls=[ToolCall(id="1", name="cancel", arguments={})])
        state.messages.append(m)
        return m, state
    LLMAgent.generate_next_message, orig = fake, LLMAgent.generate_next_message
    try:
        a = cls(tools=[], domain_policy="p", llm="x", gate_factory=None)
        a.writes = {"cancel"}
        st = a.get_init_state()
        msg, st = a.generate_next_message(UserMessage(role="user", content="hi"), st)
        assert msg.tool_calls and st.messages[-1] is msg  # no gate: untouched
        a.gate = lambda c, s: Decision(Action.CONFIRM, "r")
        msg, st = a.generate_next_message(UserMessage(role="user", content="hi"), st)
        assert not msg.tool_calls and st.messages[-1] is msg and a.decisions[0][1] == "confirm"
    finally:
        LLMAgent.generate_next_message = orig


def test_llm_cache(tmp_path):
    from raa.llm import LLMClient
    from raa.v2.llm_cache import CachedLLM

    class Inner(LLMClient):
        calls = 0

        def complete_json(self, system, user):
            Inner.calls += 1
            return '{"a": 1}'
    c = CachedLLM(Inner(), "m", cache_dir=tmp_path)
    assert c.complete_json("s", "u") == c.complete_json("s", "u") and Inner.calls == 1 and (c.hits, c.misses) == (1, 1)
    c.complete_json("s", "other")
    assert Inner.calls == 2
    off = CachedLLM(Inner(), "m", cache_dir=tmp_path, offline=True)
    assert off.complete_json("s", "u") == '{"a": 1}'
    with pytest.raises(KeyError):
        off.complete_json("new", "u")
    assert off.key("s", "u") != CachedLLM(Inner(), "m2", cache_dir=tmp_path).key("s", "u")
