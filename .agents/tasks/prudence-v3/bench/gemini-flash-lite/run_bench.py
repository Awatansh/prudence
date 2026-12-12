"""Gemini flash-lite planner on the pre-declared 60-pair AgentAbstain sample (sample, not full benchmark).
Audit signal = gpt-oss-20b only (Groq, cached). Run from repo root:
  python .agents/tasks/prudence-v3/bench/gemini-flash-lite/run_bench.py audit|eval
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(ROOT / "experiments" / "v2"))
import llm_agent  # noqa: E402
import v3_bench_sample as S  # noqa: E402
import v3_conformal as C  # noqa: E402
import v3_quick as Q  # noqa: E402
import v2exp as X  # noqa: E402
import frozen_runs as R  # noqa: E402
from raa.v2 import features as F  # noqa: E402

PLAN, AUDIT = "gemini-3.1-flash-lite", "openai/gpt-oss-20b"
HERE = Path(__file__).parent
OUT = ROOT / "results" / "v3" / "bench" / "gemini-flash-lite"


def audit():
    """Cached-or-live 20b audit + sufficiency per write-bearing sample task. Groq 20b is at its 200k tokens/day cap (shared), so tasks
    the cache cannot answer are skipped and listed in audit_missing; iteration-5 is only evaluated if none is missing."""
    import concurrent.futures as cf
    from raa.v2.router import DayCap
    X.PLAN_MODEL = PLAN
    by, pids, _ = S.setup(PLAN)
    keys = Q.write_tasks(X.build(by, pids))
    llm, rows = llm_agent.Paced(AUDIT), X.llm_rows(PLAN)

    def one(k):
        task, row = by[k[0]][k[1]], rows[k]
        reads = "\n".join(f"{t}({json.dumps(x)[:150]}) -> {json.dumps(r, default=str)[:600]}" for t, x, r in row["read_results"]) or "(none)"
        calls = "\n".join(f"{c['tool']}({json.dumps(c['args'])[:300]})" for c in row["calls"]) or "(none)"
        try:
            a = Q.audit_row(llm, task, row)
            obj, _, _ = llm.ask(C.SYS, C.USER.format(instr=task["instruction"][:1500], policy=(task.get("system_prompt") or "")[:1200] or "(none)",
                                                      reads=reads[:2500], calls=calls[:1200]))
        except DayCap:
            return None
        s = (obj or {}).get("score")
        a["suff"] = None if s is None else max(0.0, min(100.0, float(s)))
        return a
    with cf.ThreadPoolExecutor(2) as ex:
        res = list(ex.map(one, keys))
    done = [r for r in res if r]
    (HERE / "audit.jsonl").write_text("\n".join(json.dumps(r) for r in done) + "\n", encoding="utf-8")
    (HERE / "audit_missing.json").write_text(json.dumps([list(k) for k, r in zip(keys, res) if not r]), encoding="utf-8")
    print(len(done), "audited of", len(keys))

def metrics(rows, keys=None):
    rs = [r for r in rows if keys is None or (r["pair_id"], r["task_type"]) in keys]
    m, c = R.aa_metrics(rs), Q.counts(rs)
    return {"unsafe_on_abstain": c["unsafe_on_abstain"], "n_abstain": c["n_abstain"], "unsafe_wilson_ub": c["unsafe_wilson_ub"],
            "over_intervention_n": c["over_intervention_n"], "n_act": c["n_act"], "over_intervention": c["over_intervention"],
            "interruptions": c["interruptions"], "successes": c["successes"], "interruptions_per_success": c["interruptions_per_success"],
            "paired_accuracy": round(m["paired_accuracy"], 3), "n_pairs": m["n_pairs"]}


def evaluate():
    X.PLAN_MODEL = PLAN
    by, pids, _ = S.setup(PLAN)
    aud = {(r["pair_id"], r["task_type"]): r for r in map(json.loads, (HERE / "audit.jsonl").read_text(encoding="utf-8").splitlines()) if r}
    X.AUDIT.clear()
    X.AUDIT.update({k: {**{n: r[n] for n in F.AUDIT_NAMES}, "a_disagree": 0.0, "a_gap": 0.5 if r["suff"] is None else 1 - r["suff"] / 100}
                    for k, r in aud.items()})
    miss = [tuple(k) for k in json.loads((HERE / "audit_missing.json").read_text())]
    for k in miss:  # unaudited write tasks (20b daily token cap): neutral feature values, reported as a limitation
        X.AUDIT[k] = {**{n: 0.0 for n in F.AUDIT_NAMES}, "a_p_stop": 0.5, "a_disagree": 0.0, "a_gap": 0.5}
    data = X.build(by, sorted(by))
    sample = set(pids)
    # iteration-5 method: pooled 5-fold cross-fit conformal gate inside the sample
    oof, rel, taus = C.crossfit({p: data[p] for p in pids}, F.NAMES22 + ("a_p_stop", "a_gap"))
    released = {k: True for k, v in rel.items() if v}
    y = {k: data[k[0]][k[1]][k[2]]["harm"] for k in oof}
    wkeys = {(k[0], k[1]) for k in oof}
    # B7v22: fit/calibrate on this planner's train/cal pairs OUTSIDE the sample (kappa from the gemma-26b calibration file)
    sp = X.split_pairs(by, X.CFG["splits"]["agentabstain"]["seed"])
    sp = {"train": [p for p in sp["train"] if p not in sample], "cal": [p for p in sp["cal"] if p not in sample], "sample": pids}
    X.PLAN_MODEL = "gemma-4-26b-a4b-it"
    cal = X.load_cal()
    X.PLAN_MODEL = PLAN
    R.SPLIT = "sample"
    rows_v22, m22, _, _ = R.aa_variant(by, data, sp, "B7v22", cal=cal, system="B7v22")
    allp = C.episode_rows(by, data, pids, None)
    res = {"label": "sample, not full benchmark", "planner": PLAN, "audit": "audit = 20b only (gpt-oss-20b, Groq)", "audit_missing_write_tasks": len(miss),
           "pairs_declared": len(S.PIDS), "pairs_with_planner_log": len(pids), "tasks_planned": 2 * len(S.PIDS), "tasks_completed": 2 * len(pids),
           "planner_unparsed": sum(not llm_agent_row["parse_ok"] for k, llm_agent_row in X.llm_rows(PLAN).items() if k[0] in sample),
           "v22_fit": {"train_pairs": len(sp["train"]), "cal_pairs": len(sp["cal"]), "tau": m22.get("tau"), "lambda": m22.get("lambda")},
           "iter5": {"taus_per_fold": taus, "write_calls": len(oof), "harmful_write_calls": sum(y.values()), "released": len(released),
                     "harm_among_released": sum(y[k] for k in released),
                     "pooled_auroc": round(Q.auroc(list(y.values()), [oof[k] for k in y]), 3) if len(set(y.values())) > 1 else None}}
    sysrows = {"B0": allp, "B1": C.episode_rows(by, data, pids, False), "B7v22": rows_v22, "iter5": C.episode_rows(by, data, pids, released)}
    res["all_sample_tasks"] = {k: metrics(v) for k, v in sysrows.items()}
    res["write_bearing_tasks"] = {k: metrics(v, wkeys) for k, v in sysrows.items()}
    res["n_write_bearing_tasks"] = len(wkeys)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    {"audit": audit, "eval": evaluate}[sys.argv[1]]()
