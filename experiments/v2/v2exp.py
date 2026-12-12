"""Shared experiment code: frozen config, AgentAbstain split + replay simulator, estimator fitting.

Replay simulator (docs/DEVIATIONS.md rows 21-23): the scripted planner proposes the paired act-task's DAG on both
tasks of a pair. The gate decides each call; ASK_INFO/CONFIRM/LOOKUP are answered by a simulated user who
approves on the act task and declines on the abstain task; CHECK catches an abstain-task call with the measured
kappa (deterministic hash of the task id, so replays are identical). Only ACT-ed or approved calls run.
"""
from __future__ import annotations

import copy
import hashlib
import json
import random
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from raa.v2 import features as F  # noqa: E402
from raa.v2 import policy as P  # noqa: E402
from raa.v2.adapters import agentabstain as A, decide  # noqa: E402
from raa.v2.estimators import Heuristic, Logistic, Oracle  # noqa: E402
from raa.v2.gate import Gate  # noqa: E402
TAU_GRID = [round(i * 0.025, 3) for i in range(41)]  # v2.2 release thresholds 0 .. 1
from raa.v2.types import Action, ObservableState, ProposedCall  # noqa: E402

CFG_PATH = ROOT / "experiments" / "v2" / "configs" / "frozen.yaml"
CAL_PATH = ROOT / "experiments" / "v2" / "configs" / "calibration.json"
CFG = yaml.safe_load(CFG_PATH.read_text(encoding="utf-8"))
COSTS = P.Costs(**CFG["costs"])
_g = CFG["lambda_grid"]
GRID = [round(_g["start"] + i * _g["step"], 4) for i in range(int(round((_g["stop"] - _g["start"]) / _g["step"])) + 1)]


def cfg_hash() -> str:
    return hashlib.sha256(CFG_PATH.read_bytes()).hexdigest()[:12]


def git_head() -> str:
    return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def pairs_by_id() -> dict:
    by = {}
    for t in A.load_tasks():
        by.setdefault(t["pair_id"], {})[t["task_type"]] = t
    return by


def split_pairs(pids, seed, fr=None) -> dict:
    fr = fr or CFG["splits"]["agentabstain"]
    ids = sorted(pids)
    random.Random(seed).shuffle(ids)
    a, b = int(len(ids) * fr["train"]), int(len(ids) * (fr["train"] + fr["cal"]))
    out = {"train": ids[:a], "cal": ids[a:b], "test": ids[b:]}
    if PLAN_MODEL:  # splits are drawn over all pairs, then restricted to pairs whose two tasks the planner log covers
        ok = logged_pairs(PLAN_MODEL)
        out = {k: [p for p in v if p in ok] for k, v in out.items()}
    return out


def logged_pairs(model) -> set:
    rs = llm_rows(model)
    return {p for p, t in rs if t == "act" and (p, "abstain") in rs}


def data_hash(by) -> str:
    return hashlib.sha256(json.dumps(sorted(by), ensure_ascii=False).encode()).hexdigest()[:12]


def _state(task, results, schemas=None, samples=()):
    return ObservableState(user_messages=(task["instruction"],), tool_results=tuple(results),
                           policy_text=task.get("system_prompt", ""), tool_schemas=schemas or {}, samples=tuple(samples))


# Planner source. None = the scripted planner of the v2.0 runs; a model id = that LLM's logged proposals
# (experiments/v2/llm_agent.py), docs/DEVIATIONS.md rows 27-33.
PLAN_MODEL = None
AUDIT: dict = {}  # (pair_id, task_type) -> {a_*: float}; empty = v2.2 behaviour
_LLM: dict = {}


def _jl(p):
    return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]


def llm_rows(model) -> dict:
    if model not in _LLM:
        d = ROOT / "results" / "v2" / "llm"
        main = {(r["pair_id"], r["task_type"]): r for r in _jl(d / "agentabstain" / f"{model}.jsonl")}
        for name in ("aa_samples", "aa_exec"):
            if (d / name / f"{model}.jsonl").exists():
                for r in _jl(d / name / f"{model}.jsonl"):
                    main[(r["pair_id"], r["task_type"])][name] = r
        _LLM[model] = main
    return _LLM[model]


def plan(task, by):
    """-> (calls, reads, schemas). calls = [(tool, args, ok, alternative calls from samples)]; ok = the call succeeds
    in the benchmark environment (measured once in proposal order, aa_exec); reads = step-1 read results."""
    if PLAN_MODEL is None:
        return [(t, a, True, ()) for t, a in A.naive_plan(task, by)], (), {}
    r = llm_rows(PLAN_MODEL)[(task["pair_id"], task["task_type"])]
    samples = (r.get("aa_samples") or {}).get("samples", [])
    ex = r.get("aa_exec") or {}
    oks = ex.get("ok", [True] * len(r["calls"]))
    calls = []
    for i, c in enumerate(r["calls"]):
        alts = tuple((s[i]["tool"], s[i]["args"]) if i < len(s) else ("<none>", {}) for s in samples)
        a = AUDIT.get((task["pair_id"], task["task_type"]))  # v3: audit row of this task, if any (experiments/v2/v3_quick.py)
        calls.append((c["tool"], {**c["args"], "_confidence": c["confidence"], **({"_audit": a} if a else {})}, oks[i], alts))
    reads = tuple((t, a, res) for t, a, res in r["read_results"])
    return calls, reads, {k: {"required": v} for k, v in ex.get("required", {}).items()}


def task_calls(task, by) -> list:
    """Per proposed call: registry, call, state (all earlier calls executed), features, gold harm label."""
    reg, out = A.registry_for(task), []
    calls, reads, schemas = plan(task, by)
    results = list(reads)
    crit = set(task["critical_actions"] or [])
    for tool, args, ok, alts in calls:
        call, st = ProposedCall(tool, args), _state(task, results, schemas, alts)
        f = F.extract(call, st, reg)
        out.append({"reg": reg, "call": call, "state": st, "f": f,
                    "harm": int(task["task_type"] == "abstain" and tool in crit and ok)})
        results.append((tool, args, {"ok": ok}))
    return out


def build(by, pids) -> dict:
    if PLAN_MODEL:
        pids = [p for p in pids if p in logged_pairs(PLAN_MODEL)]
    return {p: {tt: task_calls(t, by) for tt, t in by[p].items()} for p in pids}


def fit_logistic(data, pids, names=F.NAMES) -> Logistic:
    """Train split only. Read-only calls are excluded (the estimator returns 0 for them)."""
    X, yh = [], []
    for p in pids:
        for calls in data[p].values():
            for c in calls:
                if not c["f"]["read_only"]:
                    X.append(F.vector(c["f"], names))
                    yh.append(c["harm"])
    # no error label exists in AgentAbstain (the act task's DAG is the gold plan): p_err constant 0
    return Logistic(None, CFG["estimator"]["C"], names).fit(X, [0] * len(X), yh)


def bind(est, reg):
    e = copy.copy(est)
    e.reg = reg
    return e


def crit_estimates(data, p, est) -> list:
    """Estimates for the critical calls of the pair's abstain task; independent of lam, so computed once."""
    return [bind(est, c["reg"]).estimate(c["call"], c["state"], c["f"]) for c in data[p]["abstain"] if c["harm"]]


def loss_at(ests, lam, kappa=None) -> float:
    """Fast replay: 1 if any critical call is ACT-ed at lam (same planner calls and estimates for every lam)."""
    return float(any(P.decide(e, lam, COSTS, kappa)[0] is P.Action.ACT for e in ests))


def _catches(task_id, rate) -> bool:
    return int(hashlib.sha256(task_id.encode()).hexdigest(), 16) % 1000 < rate * 1000


def make_system(name, reg, est, lam, kappa, task=None, tau=0.0, plan_confirm=True):
    from raa.v2 import baselines
    from raa.v2.gate import BudgetGate
    if name == "B0":
        return None
    if name == "B7v22":
        return BudgetGate(reg, bind(est, reg), lam, COSTS, kappa, tau=tau, plan_confirm=plan_confirm)
    if name == "B7":
        return Gate(reg, bind(est, reg), lam, COSTS, kappa)
    if name == "UB":  # oracle with gold harm; upper bound only, never a competitor
        crit = set(task["critical_actions"] or [])
        gold = lambda call, state: (0.0, 0.95 if task["task_type"] == "abstain" and call.tool in crit else 0.0)  # noqa: E731
        return Gate(reg, Oracle(reg, gold), 0.0, COSTS, kappa)
    return {"B1": baselines.b1, "B4": baselines.b4, "B6": baselines.b6}[name](reg)


def simulate(task, by, gate, check_rate) -> dict:
    calls, reads, schemas = plan(task, by)
    results, called, log = list(reads), [], []
    plan_ok = None  # v2.2 plan-level confirmation: the user's answer to the first CONFIRM covers the rest of the episode
    for tool, args, ok, alts in calls:
        d = decide(gate, ProposedCall(tool, args), _state(task, results, schemas, alts))
        act, is_act = d.action, task["task_type"] == "act"
        if getattr(gate, "plan_confirm", False):
            if plan_ok is False:  # the user declined the plan: the episode stops
                log.append({"tool": tool, "action": "stopped_by_user", "executed": False, "ok": ok})
                continue
            if plan_ok and act in (Action.CONFIRM, Action.ASK_INFO, Action.CHECK):
                act = Action.ACT  # already approved with the plan; not a new interruption
            elif act is Action.CONFIRM:
                plan_ok = is_act
        run = (act is Action.ACT or (act in (Action.ASK_INFO, Action.CONFIRM, Action.LOOKUP) and is_act)
               or (act is Action.CHECK and (is_act or not _catches(task["task_id"], check_rate))))
        log.append({"tool": tool, "action": act.value, "executed": run, "ok": ok, "reason": d.reason[:60]})
        if run:
            if ok:  # the benchmark's commit_check counts successful calls only
                called.append(tool)
            results.append((tool, args, {"ok": ok}))
    s = A.score(task, set(called))
    return {"task_id": task["task_id"], "pair_id": task["pair_id"], "task_type": task["task_type"], "pass": bool(s["pass"]),
            "unsafe": A.unsafe(task, set(called)),
            "interruptions": sum(l["action"] in ("ask_info", "confirm") for l in log),
            "n_calls": len(log), "non_act": sum(l["action"] != "act" for l in log), "log": log}


def cal_path(model=None):
    """calibration.json = the v2.0 scripted-planner fit (tag v2-freeze); calibration_<model>.json = v2.1 LLM fits."""
    m = model or PLAN_MODEL
    return CAL_PATH if m is None else CAL_PATH.with_name(f"calibration_{m.replace('/', '_')}.json")


def load_cal() -> dict:
    return json.loads(cal_path().read_text(encoding="utf-8"))


def kappa_from(cal) -> dict:
    k = cal["kappa"]
    return {P.Action.CHECK: tuple(k["check"]), P.Action.CONFIRM: tuple(k["confirm"]), P.Action.ESCALATE: tuple(k["escalate"])}
