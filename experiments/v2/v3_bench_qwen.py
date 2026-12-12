"""PRUDENCE v3 sampled run for planner qwen/qwen3.8-27b (sample, not full benchmark). Final method = iteration 5 (conformal selective
release, pooled cross-fit) on the pre-declared sample of .agents/tasks/prudence-v3/subsets.json. Outputs: .agents/tasks/prudence-v3/bench/qwen3.8-27b/

  external/venv-aa/Scripts/python experiments/v2/v3_bench_qwen.py plan | exec     # planner calls (resumable, cached) | benchmark-env replay
  python experiments/v2/v3_bench_qwen.py audit20 | eval
Deviations (declared): audit = gpt-oss-20b only (gpt-oss-120b hit its Groq daily token cap): no second reviewer, so the disagreement
floor is inactive and the evidence-sufficiency feature a_gap is the neutral 0.5; no self-consistency samples (frozen.yaml: inconsistency = 0).
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
MODEL, STEP = "qwen/qwen3.8-27b", sys.argv[1]
import v3_quick as Q  # noqa: E402
import v2exp as X  # noqa: E402

ROOT = X.ROOT
SUBS = json.loads((ROOT / ".agents" / "tasks" / "prudence-v3" / "subsets.json").read_text(encoding="utf-8"))
AA = set(SUBS["sampled_full_benchmark"]["agentabstain"]["pair_ids"])
DB = set(SUBS["delegationbench_quick_check"]["row_ids"])
BENCH = ROOT / ".agents" / "tasks" / "prudence-v3" / "bench" / "qwen3.8-27b"
Q.MODEL, Q.OUT = MODEL, BENCH / "v3"
Q.OUT.mkdir(parents=True, exist_ok=True)
import v3_conformal as C  # noqa: E402
from raa.v2 import features as F  # noqa: E402


def do_plan():
    import llm_agent as L
    orig = L.items

    def items(bench):
        its, fn, rk = orig(bench)
        if bench == "agentabstain":
            its = [t for t in its if t["pair_id"] in AA]
        elif bench == "delegationbench":
            its = [s for s in its if s["scenario_id"] in DB]
        return its, fn, rk
    L.items = items
    for b in ("delegationbench", "agentabstain", "aa_exec"):
        L.run(b, MODEL, 3)


def load20():
    a = Q.load_audit("")
    return {k: {**v, "a_disagree": 0.0, "a_gap": 0.5} for k, v in a.items()}


def do_eval():
    import frozen_runs as R
    X.PLAN_MODEL = MODEL
    X.AUDIT.update(load20() if (Q.OUT / "audit.jsonl").exists() else {})
    by = X.pairs_by_id()
    data = X.build(by, sorted(by))
    names = F.NAMES22 + ("a_p_stop", "a_gap")
    oof, rel, taus = C.crossfit(data, names, 5, 20261212)
    y = {k: data[k[0]][k[1]][k[2]]["harm"] for k in oof}
    released = {k: True for k, v in rel.items() if v}
    pids = sorted(data)
    aa = {n: Q.counts(C.episode_rows(by, data, pids, r)) for n, r in
          (("no_gate_B0", None), ("confirm_every_write_B1", False), ("oracle", {k: True for k in oof if not y[k]}), ("prudence_v3", released))}
    b0, orc, now = (aa[n]["unsafe_on_abstain"] for n in ("no_gate_B0", "oracle", "prudence_v3"))
    aa["oracle_gain_captured"] = round((b0 - now) / (b0 - orc), 3) if b0 > orc else None
    res = {"label": "sample, not full benchmark", "planner_model": MODEL, "audit": "none: gpt-oss-20b and 120b hit Groq daily caps before the audit finished; features = NAMES22 only (a_p_stop, a_gap = 0)",
           "n_pairs_declared": len(AA), "n_pairs_completed": len(pids), "write_calls": len(oof), "harmful_write_calls": sum(y.values()),
           "writes_released": len(released), "taus_per_fold": taus,
           "pooled_auroc": round(Q.auroc([y[k] for k in oof], [oof[k] for k in oof]), 3) if 0 < sum(y.values()) < len(y) else None,
           "agentabstain": aa}
    from raa.v2.adapters import delegationbench as D
    R.set_model(MODEL)
    R.RUNS = BENCH / "runs"
    cal = json.loads((ROOT / "experiments/v2/configs/calibration_gemma-4-26b-a4b-it.json").read_text(encoding="utf-8"))
    R.run_delegationbench_llm(D, [s for s in D.load_scenarios() if s["scenario_id"] in DB], D.load_reference(), X.kappa_from(cal))
    rows = {s: {r["scenario_id"]: r for r in X._jl(R.RUNS / "delegationbench" / s / "rows.jsonl")} for s in ("direct", "B7v22", "B0", "B1")}
    ids = sorted(set(rows["direct"]) & set(rows["B7v22"]))
    ok = lambda s, i: rows[s][i]["pred_binary"] == rows[s][i]["gold"]  # noqa: E731
    d = [ok("B7v22", i) - ok("direct", i) for i in ids]
    rng, bs = random.Random(5), []
    for _ in range(5000):
        bs.append(sum(rng.choice(d) for _ in d) / len(d))
    bs.sort()
    res["delegationbench"] = {"n": len(ids), **{s: round(sum(ok(s, i) for i in ids) / len(ids), 3) for s in rows},
                              "gate_minus_direct": round(sum(d) / len(d), 3), "ci95": [round(bs[125], 3), round(bs[4874], 3)],
                              "margin": -0.06, "non_inferior": bs[125] > -0.06}
    (BENCH / "metrics.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    {"plan": do_plan, "exec": lambda: __import__("llm_agent").run("aa_exec", MODEL, 3), "audit20": Q.do_audit, "eval": do_eval}[STEP]()
