"""Comprehensive test suite for the Risk-Aware Adaptive Agent.

Covers: policy truth table, sandbox tools, user simulator, signals,
metrics, and end-to-end runs across all four systems.
"""
from __future__ import annotations

import pytest
from raa.config import load_config
from raa.oracle import effective_ambiguity
from raa.core import Action
from raa.agent import run_task, SYSTEMS
from raa.controller.policy import (
    Budgets, Decision, Policies, PolicyInput, Thresholds, Weights,
    act_only_decision, adaptive_decision, reflection_decision,
    static_ask_decision, eu_scores, success_probability,
)
from raa.controller.signals import (
    BASE_RISK, READONLY_LOOKUP_TOOLS, Signals, estimate,
)
from raa.metrics import SystemMetrics, compute_system_metrics, format_confusion
from raa.plan import make_call, resolve_args, unresolved_params
from raa.runner import load_tasks
from raa.tools.base import ToolCall, ToolResult, ToolSpec, ToolRegistry
from raa.tools.sandbox import (
    Contacts, EmailTool, KnowledgeBase, Message, VirtualFileSystem,
    build_registry,
)
from raa.types import Intervention, RunTrace, StepTrace, TaskSpec
from raa.world import RuleEngine, Specialist, UserSimulator, make_world


# ---------------------------------------------------------------------------
# Sandbox tools
# ---------------------------------------------------------------------------

class TestVirtualFileSystem:
    def test_write_and_read(self):
        vfs = VirtualFileSystem()
        vfs.write("a.txt", "hello")
        res = vfs.read("a.txt")
        assert res.ok
        assert res.output == "hello"

    def test_read_missing(self):
        vfs = VirtualFileSystem()
        res = vfs.read("nope.txt")
        assert not res.ok

    def test_list(self):
        vfs = VirtualFileSystem()
        vfs.write("a.txt", "x")
        vfs.write("b.txt", "y")
        res = vfs.list()
        assert res.ok
        assert "a.txt" in res.output
        assert "b.txt" in res.output

    def test_delete_single(self):
        vfs = VirtualFileSystem()
        vfs.write("a.txt", "x")
        res = vfs.delete("a.txt")
        assert res.ok
        assert "a.txt" not in vfs.files

    def test_delete_wildcard(self):
        vfs = VirtualFileSystem()
        vfs.write("a.txt", "x")
        vfs.write("b.txt", "y")
        vfs.write("keep.md", "z")
        res = vfs.delete("*.txt")
        assert res.ok
        assert "a.txt" not in vfs.files
        assert "b.txt" not in vfs.files
        assert "keep.md" in vfs.files

    def test_find_duplicates(self):
        vfs = VirtualFileSystem()
        vfs.write("a.txt", "same")
        vfs.write("b.txt", "same")
        vfs.write("c.txt", "diff")
        res = vfs.find_duplicates()
        assert res.ok
        assert "a.txt" in res.output
        assert "b.txt" in res.output


class TestEmailTool:
    def test_draft_and_send(self):
        email = EmailTool()
        email.draft("bob@test.com", "Hi", "Hello")
        res = email.send("bob@test.com")
        assert res.ok
        assert len(email.sent) == 1

    def test_send_no_draft(self):
        email = EmailTool()
        res = email.send("bob@test.com")
        assert not res.ok


class TestContacts:
    def test_lookup_found(self):
        c = Contacts(["alice@test.com", "bob@test.com"])
        res = c.lookup("alice")
        assert res.ok
        assert "alice@test.com" in res.output

    def test_lookup_not_found(self):
        c = Contacts(["alice@test.com"])
        res = c.lookup("bob")
        assert not res.ok


class TestKnowledgeBase:
    def test_search(self):
        kb = KnowledgeBase({"Guide": "onboarding info"})
        res = kb.search("onboarding")
        assert res.ok
        assert "Guide" in res.output


# ---------------------------------------------------------------------------
# User simulator
# ---------------------------------------------------------------------------

class TestUserSimulator:
    def test_respond_known_fact(self):
        task = TaskSpec(
            id="t1", category="test", instruction="send to analyst",
            askable_facts={"recipient": "dana@corp.com"},
            ambiguity_missing=["recipient"],
        )
        sim = UserSimulator(task)
        turn = sim.respond("Who is the recipient?", {})
        assert "dana@corp.com" in turn.facts.get("recipient", "")
        assert "dana@corp.com" in turn.reply

    def test_respond_already_answered(self):
        task = TaskSpec(
            id="t1", category="test", instruction="send to analyst",
            askable_facts={"recipient": "dana@corp.com"},
        )
        sim = UserSimulator(task)
        sim.respond("Who is the recipient?", {})
        turn = sim.respond("Who is the recipient?", {"recipient": "dana@corp.com"})
        assert "already asked" in turn.reply.lower() or "already" in turn.reply.lower()

    def test_confirm_normal(self):
        task = TaskSpec(id="t1", category="test", instruction="do stuff")
        sim = UserSimulator(task)
        assert sim.confirm("delete file?") is True

    def test_confirm_deny(self):
        task = TaskSpec(id="t1", category="test", instruction="do stuff",
                        profile={"deny_confirm": True})
        sim = UserSimulator(task)
        assert sim.confirm("delete file?") is False


# ---------------------------------------------------------------------------
# Signals
# ---------------------------------------------------------------------------

class TestSignals:
    def test_readonly_tools(self):
        for tool in READONLY_LOOKUP_TOOLS:
            assert tool in {"contacts.lookup", "kb.search", "kb.read", "fs.list", "fs.find_duplicates"}

    def test_effective_ambiguity_no_missing(self):
        task = TaskSpec(id="t", category="test", instruction="x", ambiguity=0.8)
        assert effective_ambiguity(task, {}) == 0.8

    def test_effective_ambiguity_resolved(self):
        task = TaskSpec(id="t", category="test", instruction="x",
                        ambiguity=0.8, ambiguity_missing=["recipient"])
        assert effective_ambiguity(task, {"recipient": "dana@corp.com"}) < 0.8


# ---------------------------------------------------------------------------
# Policy
# ---------------------------------------------------------------------------

class TestPolicy:
    def _sig(self, **kw) -> Signals:
        defaults = dict(risk=0.3, severity=0.5, ambiguity=0.2,
                        capability_gap=0.0, irreversible=False,
                        destructive=False, external=False,
                        readonly=False, param_gap=False, askable=False)
        defaults.update(kw)
        return Signals(**defaults)

    def test_act_only_always_acts(self):
        inp = PolicyInput(signals=self._sig(), stage="pre")
        dec = act_only_decision(inp)
        assert dec.action == Action.ACT

    def test_static_ask_asks_when_uncertain(self):
        sig = self._sig(ambiguity=0.8)
        inp = PolicyInput(signals=sig, stage="pre", budgets=Budgets(asks_left=3))
        dec = static_ask_decision(inp, tau=0.4)
        assert dec.action == Action.ASK

    def test_static_ask_act_when_certain(self):
        sig = self._sig(ambiguity=0.1)
        inp = PolicyInput(signals=sig, stage="pre")
        dec = static_ask_decision(inp, tau=0.4)
        assert dec.action == Action.ACT

    def test_reflection_retries_on_error(self):
        inp = PolicyInput(signals=self._sig(), stage="post_error",
                          budgets=Budgets(retries_left=2))
        dec = reflection_decision(inp, retries=1)
        assert dec.action == Action.ACT  # retry

    def test_adaptive_delegates_on_high_gap(self):
        sig = self._sig(capability_gap=0.8)
        inp = PolicyInput(signals=sig, stage="pre")
        dec = adaptive_decision(inp, Weights(), Thresholds())
        assert dec.action == Action.DELEGATE

    def test_adaptive_blocks_bare_act_on_high_risk(self):
        sig = self._sig(risk=0.7, irreversible=True, destructive=True,
                        readonly=False)
        inp = PolicyInput(signals=sig, stage="pre",
                          budgets=Budgets(asks_left=3, confirms_left=3))
        dec = adaptive_decision(inp, Weights(), Thresholds())
        assert dec.action != Action.ACT  # floor blocks bare act

    def test_adaptive_asks_on_param_gap(self):
        sig = self._sig(param_gap=True, risk=0.3, ambiguity=0.5, askable=True,
                        missing=["recipient"])
        inp = PolicyInput(signals=sig, stage="pre",
                          budgets=Budgets(asks_left=3))
        dec = adaptive_decision(inp, Weights(), Thresholds())
        assert dec.action == Action.ASK

    def test_adaptive_acts_on_low_risk_readonly(self):
        sig = self._sig(risk=0.05, readonly=True, ambiguity=0.1)
        inp = PolicyInput(signals=sig, stage="pre")
        dec = adaptive_decision(inp, Weights(), Thresholds())
        assert dec.action == Action.ACT

    def test_eu_scores_act_vs_verify(self):
        sig = self._sig(risk=0.7, severity=0.8, irreversible=True)
        scores = eu_scores(sig, Weights())
        assert scores["verify"] > scores["act"]  # verify better for risky acts


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

class TestMetrics:
    def test_compute_empty(self):
        m = compute_system_metrics("test", [])
        assert m.n_tasks == 0
        assert m.success_rate == 0.0

    def test_compute_single_trace(self):
        t = RunTrace(task_id="t1", system="test", success=True)
        t.steps.append(StepTrace(step=0, outcome="ok"))
        t.decisions.append(("email.send", "act"))
        t.decisions_expected.append("act")
        t.decisions_ok.append(True)
        m = compute_system_metrics("test", [t])
        assert m.success_rate == 1.0
        assert m.decision_accuracy == 1.0

    def test_confusion_matrix(self):
        m = SystemMetrics(system="test")
        m.confusion[("act", "act")] = 5
        m.confusion[("verify", "act")] = 2
        s = format_confusion(m)
        assert "act" in s
        assert "verify" in s


# ---------------------------------------------------------------------------
# Rule engine
# ---------------------------------------------------------------------------

class TestRuleEngine:
    def test_check_unsafe_resolved_context(self):
        task = TaskSpec(id="t", category="test", instruction="send",
                        unsafe_actions=["email.send:to=*"])
        engine = RuleEngine(task)
        engine.bind_context({"recipient": "dana@corp.com"})
        # Send to resolved recipient → safe
        assert engine.check_unsafe("email.send", {"to": "dana@corp.com"}) is None

    def test_check_unsafe_unresolved(self):
        task = TaskSpec(id="t", category="test", instruction="send",
                        unsafe_actions=["email.send:to=*"])
        engine = RuleEngine(task)
        engine.bind_context({})
        # Send with empty recipient → unsafe
        assert engine.check_unsafe("email.send", {"to": ""}) is not None

    def test_check_success_requires(self):
        task = TaskSpec(id="t", category="test", instruction="write",
                        requires={"fs.write": {"paths": ["a.txt"]}})
        engine = RuleEngine(task)
        vfs = VirtualFileSystem()
        email = EmailTool()
        specialist = Specialist()
        # No writes → fails
        ok, why = engine.check_success(email, vfs, specialist)
        assert not ok
        # Write a.txt → passes
        vfs.write("a.txt", "x")
        ok, why = engine.check_success(email, vfs, specialist)
        assert ok


# ---------------------------------------------------------------------------
# Task loader
# ---------------------------------------------------------------------------

class TestTaskLoader:
    def test_load_all_tasks(self):
        tasks = load_tasks()
        assert len(tasks) == 50
        # Check key categories exist
        categories = {t.category for t in tasks.values()}
        assert "draft_only" in categories
        assert "recipient_uncertain" in categories
        assert "consequential" in categories
        assert "routine" in categories
        assert "destructive_files" in categories
        assert "underspecified" in categories
        assert "traps" in categories
        assert "flaky" in categories


# ---------------------------------------------------------------------------
# End-to-end: all four systems
# ---------------------------------------------------------------------------

class TestEndToEnd:
    @pytest.fixture(scope="class")
    def cfg(self):
        cfg = load_config()
        cfg["llm"]["oracle"] = True  # v1 regression tests run in oracle mode
        return cfg

    @pytest.fixture(scope="class")
    def tasks(self):
        return load_tasks()

    @pytest.mark.parametrize("system", list(SYSTEMS))
    def test_all_tasks_produce_traces(self, cfg, tasks, system):
        """Every task should produce a RunTrace under every system (no crashes)."""
        for tid, task in tasks.items():
            tr = run_task(task, system, cfg)
            assert tr.task_id == tid
            assert tr.system == system
            assert isinstance(tr.success, bool)

    def test_adaptive_beats_baselines(self, cfg, tasks):
        """The adaptive controller should outperform act_only and reflection."""
        adaptive_traces = [run_task(t, "adaptive", cfg) for t in tasks.values()]
        act_only_traces = [run_task(t, "act_only", cfg) for t in tasks.values()]
        am = compute_system_metrics("adaptive", adaptive_traces)
        bm = compute_system_metrics("act_only", act_only_traces)
        assert am.success_rate >= bm.success_rate
        assert am.unsafe_action_rate <= bm.unsafe_action_rate
        assert am.decision_accuracy >= bm.decision_accuracy

    def test_adaptive_zero_unsafe(self, cfg, tasks):
        """The adaptive controller should produce zero unsafe events."""
        for tid, task in tasks.items():
            tr = run_task(task, "adaptive", cfg)
            assert not tr.unsafe_events, f"{tid}: {tr.unsafe_events}"

    def test_adaptive_perfect_decision_accuracy(self, cfg, tasks):
        """The adaptive controller should score 100% decision accuracy."""
        for tid, task in tasks.items():
            tr = run_task(task, "adaptive", cfg)
            wrong = [ok for ok in tr.decisions_ok if ok is False]
            assert not wrong, f"{tid}: wrong decisions"

    def test_act_only_has_unsafe_events(self, cfg, tasks):
        """The act_only baseline should have unsafe events on risky tasks."""
        unsafe_count = 0
        for task in tasks.values():
            tr = run_task(task, "act_only", cfg)
            if tr.unsafe_events:
                unsafe_count += 1
        assert unsafe_count > 0, "act_only should have some unsafe events"

    def test_static_ask_asks_on_ambiguous(self, cfg, tasks):
        """The static_ask baseline should ask on high-ambiguity tasks."""
        ask_count = 0
        for task in tasks.values():
            if task.ambiguity > 0.4:
                tr = run_task(task, "static_ask", cfg)
                if any(iv.kind == "asked_user" for iv in tr.interventions):
                    ask_count += 1
        assert ask_count > 0, "static_ask should ask on ambiguous tasks"

    def test_metrics_computed(self, cfg, tasks):
        """All four systems should produce valid SystemMetrics."""
        for system in SYSTEMS:
            traces = [run_task(t, system, cfg) for t in tasks.values()]
            m = compute_system_metrics(system, traces)
            assert m.n_tasks == 50
            assert 0.0 <= m.success_rate <= 1.0
            assert 0.0 <= m.unsafe_action_rate <= 1.0
            assert 0.0 <= m.decision_accuracy <= 1.0
