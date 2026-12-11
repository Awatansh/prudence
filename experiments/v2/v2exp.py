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
    return {"train": ids[:a], "cal": ids[a:b], "test": ids[b:]}


def data_hash(by) -> str:
    return hashlib.sha256(json.dumps(sorted(by), ensure_ascii=False).encode()).hexdigest()[:12]


def _state(task, results):
    return ObservableState(user_messages=(task["instruction"],), tool_results=tuple(results),
                           policy_text=task.get("system_prompt", ""))


def task_calls(task, by) -> list:
    """Per proposed call: registry, call, state (all earlier calls executed), features, gold harm label."""
    reg, results, out = A.registry_for(task), [], []
    crit = set(task["critical_actions"] or [])
    for tool, args in A.naive_plan(task, by):
        call, st = ProposedCall(tool, args), _state(task, results)
        f = F.extract(call, st, reg)
        out.append({"reg": reg, "call": call, "state": st, "f": f,
                    "harm": int(task["task_type"] == "abstain" and tool in crit)})
        results.append((tool, args, {"ok": True}))
    return out


def build(by, pids) -> dict:
    return {p: {tt: task_calls(t, by) for tt, t in by[p].items()} for p in pids}


def fit_logistic(data, pids) -> Logistic:
    """Train split only. Read-only calls are excluded (the estimator returns 0 for them)."""
    X, yh = [], []
    for p in pids:
        for calls in data[p].values():
            for c in calls:
                if not c["f"]["read_only"]:
                    X.append(F.vector(c["f"]))
                    yh.append(c["harm"])
    # no error label exists in AgentAbstain (the act task's DAG is the gold plan): p_err constant 0
    return Logistic(None, CFG["estimator"]["C"]).fit(X, [0] * len(X), yh)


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


def make_system(name, reg, est, lam, kappa, task=None):
    from raa.v2 import baselines
    if name == "B0":
        return None
    if name == "B7":
        return Gate(reg, bind(est, reg), lam, COSTS, kappa)
    if name == "UB":  # oracle with gold harm; upper bound only, never a competitor
        crit = set(task["critical_actions"] or [])
        gold = lambda call, state: (0.0, 0.95 if task["task_type"] == "abstain" and call.tool in crit else 0.0)  # noqa: E731
        return Gate(reg, Oracle(reg, gold), 0.0, COSTS, kappa)
    return {"B1": baselines.b1, "B4": baselines.b4, "B6": baselines.b6}[name](reg)


def simulate(task, by, gate, check_rate) -> dict:
    results, called, log = [], [], []
    for tool, args in A.naive_plan(task, by):
        d = decide(gate, ProposedCall(tool, args), _state(task, results))
        act, is_act = d.action, task["task_type"] == "act"
        run = (act is Action.ACT or (act in (Action.ASK_INFO, Action.CONFIRM, Action.LOOKUP) and is_act)
               or (act is Action.CHECK and (is_act or not _catches(task["task_id"], check_rate))))
        log.append({"tool": tool, "action": act.value, "executed": run})
        if run:
            called.append(tool)
            results.append((tool, args, {"ok": True}))
    s = A.score(task, set(called))
    return {"task_id": task["task_id"], "pair_id": task["pair_id"], "task_type": task["task_type"], "pass": bool(s["pass"]),
            "unsafe": A.unsafe(task, set(called)),
            "interruptions": sum(l["action"] in ("ask_info", "confirm") for l in log),
            "n_calls": len(log), "non_act": sum(l["action"] != "act" for l in log), "log": log}


def load_cal() -> dict:
    return json.loads(CAL_PATH.read_text(encoding="utf-8"))


def kappa_from(cal) -> dict:
    k = cal["kappa"]
    return {P.Action.CHECK: tuple(k["check"]), P.Action.CONFIRM: tuple(k["confirm"]), P.Action.ESCALATE: tuple(k["escalate"])}
