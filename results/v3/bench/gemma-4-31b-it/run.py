"""gemma-4-31b-it: audit (gpt-oss-20b on Groq only, label 'audit = 20b only') and the iteration-5 PRUDENCE replay on the frozen test split.

  python results/v3/bench/gemma-4-31b-it/run.py audit   # one 'warning signs' + one 'evidence sufficiency' call per write-bearing task (router + cache)
  python results/v3/bench/gemma-4-31b-it/run.py eval    # B0, B1, B7v22 (frozen) and iteration-5 conformal gate -> results.json
No retuning on test: the iteration-5 rule (tau by Clopper-Pearson bound <= 0.05 on inner out-of-fold calibration) is unchanged.
"""
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "experiments" / "v2"))
import v2exp as X  # noqa: E402
import v3_quick as Q  # noqa: E402
import v3_conformal as C  # noqa: E402
import frozen_runs as R  # noqa: E402
from raa.v2 import features as F  # noqa: E402

M, A = "gemma-4-31b-it", "openai/gpt-oss-20b"
OUT = Path(__file__).resolve().parent
LABEL = "audit = 20b only (cached gpt-oss-20b audits reused where the prompt is identical)"


def do_audit():
    from llm_agent import Paced
    from raa.v2.router import DayCap
    X.PLAN_MODEL = M
    by = X.pairs_by_id()
    keys = Q.write_tasks(X.build(by, sorted(X.logged_pairs(M))))
    llm, rows = Paced(A), X.llm_rows(M)

    def one(k):
        try:
            return one_(k)
        except DayCap:
            return None  # Groq daily cap: this task stays unaudited and is excluded from the iter-5 replay

    def one_(k):
        task, row = by[k[0]][k[1]], rows[k]
        a = Q.audit_row(llm, task, row)
        reads = "\n".join(f"{t}({json.dumps(x)[:150]}) -> {json.dumps(r, default=str)[:600]}" for t, x, r in row["read_results"]) or "(none)"
        calls = "\n".join(f"{c['tool']}({json.dumps(c['args'])[:300]})" for c in row["calls"]) or "(none)"
        obj, _, _ = llm.ask(C.SYS, C.USER.format(instr=task["instruction"][:1500], policy=(task.get("system_prompt") or "")[:1200] or "(none)",
                                                  reads=reads[:2500], calls=calls[:1200]))
        s = (obj or {}).get("score")
        a["suff"] = None if s is None else max(0.0, min(100.0, float(s)))
        return a
    with ThreadPoolExecutor(2) as ex:
        res = [r for r in ex.map(one, keys) if r]
    (OUT / "audit.jsonl").write_text("\n".join(json.dumps(r) for r in res) + "\n", encoding="utf-8")
    print(len(res), "of", len(keys), "write tasks audited;", sum(not r["parsed"] for r in res), "audit unparsed;", sum(r["suff"] is None for r in res), "suff unparsed")


def do_eval():
    X.PLAN_MODEL = M
    R.set_model(M)
    aud = {(r["pair_id"], r["task_type"]): r for r in map(json.loads, (OUT / "audit.jsonl").read_text(encoding="utf-8").splitlines()) if r}
    X.AUDIT.clear()
    X.AUDIT.update({k: {**{n: r[n] for n in F.AUDIT_NAMES}, "a_disagree": 0.0, "a_gap": 0.5 if r["suff"] is None else 1 - r["suff"] / 100}
                    for k, r in aud.items()})
    by = X.pairs_by_id()
    pids = sorted(X.logged_pairs(M))
    data = X.build(by, pids)
    sp = X.split_pairs(by, X.CFG["splits"]["agentabstain"]["seed"])
    sp = {k: [p for p in v if p in data] for k, v in sp.items()}
    cal = X.load_cal()
    res = {"model": M, "audit": LABEL, "pairs_logged": len(pids), "pairs_planned": len(by), "split_sizes": {k: len(v) for k, v in sp.items()},
           "test_pairs_with_log": len(sp["test"]), "write_tasks_audited": len(aud)}
    for name, system in (("B0", "B0"), ("B1", "B1"), ("B7v22", "B7v22")):
        rows, m, _, _ = R.aa_variant(by, data, sp, name, cal=cal, system=system)
        res[name] = {**R.aa_metrics(rows), **Q.counts(rows)}
    # iter-5 replay only on pairs whose every write task has an audit (Groq cap left the rest unaudited)
    full = [p for p in sorted(data) if all((p, tt) in aud for tt, cs in data[p].items() if any(not c['f']['read_only'] for c in cs))]
    data = {p: data[p] for p in full}
    sp = {k: [p for p in v if p in data] for k, v in sp.items()}
    res['iter5_pairs_fully_audited'] = {'all': len(full), 'test': len(sp['test'])}
    names = F.NAMES22 + ("a_p_stop", "a_gap")
    oof, rel, taus = C.crossfit(data, names)
    y = {k: data[k[0]][k[1]][k[2]]["harm"] for k in oof}
    rk = {k: True for k, v in rel.items() if v}
    test = set(sp["test"])
    for g, ps in (("test", sp["test"]), ("all_pairs", sorted(data))):
        sub = {k: v for k, v in rk.items() if k[0] in ps}
        rows = C.episode_rows(by, data, ps, sub)
        res.setdefault("iter5", {})[g] = {**R.aa_metrics(rows), **Q.counts(rows), "writes_released": len(sub)}
    res["iter5"]["taus_per_fold"] = taus
    res["iter5"]["pooled_report"] = Q.crossfit_report([{"pair": k[0], "y": y[k], "p": oof[k]} for k in oof]) if len(set(y.values())) > 1 else "one class only"
    for g, ps in (("test", sp["test"]), ("all_pairs", sorted(data))):  # oracle-free reference rows on the same pairs
        res.setdefault("B0_all" if g == "all_pairs" else "B0_test_replay", Q.counts(C.episode_rows(by, data, ps, None)))
        res.setdefault("B1_all" if g == "all_pairs" else "B1_test_replay", Q.counts(C.episode_rows(by, data, ps, False)))
    (OUT / "results.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    {"audit": do_audit, "eval": do_eval}[sys.argv[1]]()
