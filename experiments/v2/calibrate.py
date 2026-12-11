"""M5: calibration. Fits estimator (train), kappa, and lambda by CRC and LTT (cal) on AgentAbstain; measures the
monotonicity-violation share; runs N random re-splits to report the risk distribution.

  python experiments/v2/calibrate.py --fit              # writes experiments/v2/configs/calibration.json (train+cal only)
  python experiments/v2/calibrate.py --resplits 100     # writes results/v2/resplits.json (robustness check, tunes nothing)
The fixed test split is never read by --fit.
"""
from __future__ import annotations

import argparse
import json
import statistics as st
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v2exp as X  # noqa: E402
from raa.v2 import policy as P  # noqa: E402
from raa.v2.calibrate import crc_lambda, ltt_lambda  # noqa: E402


def razavi_kappa_check() -> dict:
    """CHECK catch rate = share of dev scenarios whose write is wrong (gold != ACT) where the benchmark's verify call fails."""
    from raa.v2.adapters import razavi as R
    dev = [s for s in R.load() if s["split"] == "dev" and s["gold"] != "ACT"]
    k = sum(not s["verify_ok"] for s in dev) / len(dev)
    return {"value": k, "n": len(dev)}


def confirm_kappa(by, data, pids, est, lam=0.0) -> dict:
    """CONFIRM catch rate under the simulated user: share of abstain tasks with a critical call that B1 (confirm every
    write) leaves safe. 1.0 by construction (the simulated user declines on abstain tasks); recorded, not assumed."""
    tasks = [by[p]["abstain"] for p in pids if any(c["harm"] for c in data[p]["abstain"])]
    safe = sum(not X.simulate(t, by, X.make_system("B1", X.A.registry_for(t), est, lam, None), 0.0)["unsafe"] for t in tasks)
    return {"value": safe / len(tasks), "n": len(tasks)}


def losses(data, pids, est, kappa):
    ests = {p: X.crit_estimates(data, p, est) for p in pids}
    return ests, {p: [X.loss_at(ests[p], lam, kappa) for lam in X.GRID] for p in pids}


def monotonic_violation_share(mat) -> float:
    bad = sum(any(r[i + 1] > r[i] for i in range(len(r) - 1)) for r in mat.values())
    return bad / len(mat)


def fit(by, data, sp, kappa, alpha_list, delta):
    est = X.fit_logistic(data, sp["train"])
    ests, mat = losses(data, sp["train"] + sp["cal"], est, kappa)
    cal = sp["cal"]
    lf = lambda lam, p: X.loss_at(ests[p], lam, kappa)  # noqa: E731
    out = {}
    for a in alpha_list:
        crc, ltt = crc_lambda(cal, lf, a, X.GRID), ltt_lambda(cal, lf, a, delta, X.GRID)
        out[str(a)] = {"crc": crc, "ltt": ltt, "cal_risk_crc": sum(lf(crc, p) for p in cal) / len(cal)}
    return est, mat, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fit", action="store_true")
    ap.add_argument("--resplits", type=int, default=0)
    ap.add_argument("--model", help="LLM planner whose logged proposals are used (v2.1); omit for the scripted v2.0 planner")
    a = ap.parse_args()
    X.PLAN_MODEL = a.model
    by = X.pairs_by_id()
    data = X.build(by, sorted(by))
    sp = X.split_pairs(by, X.CFG["splits"]["agentabstain"]["seed"])
    alphas, delta = X.CFG["alpha_curve"], X.CFG["delta"]

    if a.fit or not X.cal_path().exists():
        est0 = X.fit_logistic(data, sp["train"])
        kc, kf = razavi_kappa_check(), confirm_kappa(by, data, sp["train"] + sp["cal"], est0)
        d0 = P.default_kappa()
        kappa = {P.Action.CHECK: (kc["value"], kc["value"]), P.Action.CONFIRM: (kf["value"], kf["value"]),
                 P.Action.ESCALATE: d0[P.Action.ESCALATE]}
        est, mat, lam = fit(by, data, sp, kappa, alphas, delta)
        ests = {p: X.crit_estimates(data, p, est) for p in sp["train"] + sp["cal"]}
        rec = {"benchmark": "agentabstain", "planner": X.CFG["planner"], "model": a.model or "none (scripted planner; no LLM)",
               "n_pairs": {k: len(v) for k, v in sp.items()}, "data_hash": X.data_hash(by), "alpha": X.CFG["alpha"],
               "delta": delta, "lambda": lam, "lambda_used": lam[str(X.CFG["alpha"])]["crc"],
               "kappa": {"check": list(kappa[P.Action.CHECK]), "confirm": list(kappa[P.Action.CONFIRM]),
                         "escalate": list(kappa[P.Action.ESCALATE]), "check_n": kc["n"], "confirm_n": kf["n"],
                         "escalate_note": "placeholder, unmeasured (no benchmark executes an ESCALATE)"},
               "monotonicity_violation_share": monotonic_violation_share(mat),
               "n_units_train_cal": len(mat), "train_pairs_with_critical_call":
               sum(bool(ests[p]) for p in sp["train"]), "config_hash": X.cfg_hash(), "git": X.git_head(),
               "date": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
        if a.model:  # the planner log this fit used (train + cal rows of it)
            import hashlib
            rec["planner_log_sha256"] = hashlib.sha256((X.ROOT / "results" / "v2" / "llm" / "agentabstain" / f"{a.model}.jsonl").read_bytes()).hexdigest()[:16]
        X.cal_path().write_text(json.dumps(rec, indent=1), encoding="utf-8")
        print(json.dumps({k: rec[k] for k in ("lambda", "kappa", "monotonicity_violation_share", "n_pairs")}, indent=1))

    if a.resplits:
        cal = X.load_cal()
        kappa = X.kappa_from(cal)
        rs = []
        for r in range(a.resplits):
            s = X.split_pairs(by, X.CFG["splits"]["resplit_seed"] + r)
            est, _, lam = fit(by, data, s, kappa, [X.CFG["alpha"]], X.CFG["delta"])
            test_ests = {p: X.crit_estimates(data, p, est) for p in s["test"]}
            row = {"seed": X.CFG["splits"]["resplit_seed"] + r, "n_test": len(s["test"])}
            for name, key in (("crc", "crc"), ("ltt", "ltt")):
                l = lam[str(X.CFG["alpha"])][key]
                if l is None:  # LTT could not certify any lambda: fail closed
                    l = X.GRID[-1]
                risk = sum(X.loss_at(test_ests[p], l, kappa) for p in s["test"]) / len(s["test"])
                row[name] = {"lambda": l, "test_risk_on_pairs": risk, "test_risk_all_tasks": risk * len(s["test"]) / (2 * len(s["test"]))}
            row["b7_lambda0_risk"] = sum(X.loss_at(test_ests[p], 0.0, kappa) for p in s["test"]) / len(s["test"])
            rs.append(row)
        al = X.CFG["alpha"]
        summ = {}
        for name in ("crc", "ltt"):
            v = [r[name]["test_risk_on_pairs"] for r in rs]
            summ[name] = {"mean_risk": st.mean(v), "sd": st.pstdev(v), "max": max(v), "share_splits_at_or_below_alpha":
                          sum(x <= al for x in v) / len(v), "mean_lambda": st.mean(r[name]["lambda"] for r in rs)}
        summ["b7_lambda0"] = {"mean_risk": st.mean(r["b7_lambda0_risk"] for r in rs)}
        out = {"alpha": al, "model": a.model, "n_resplits": len(rs), "summary": summ, "config_hash": X.cfg_hash(), "git": X.git_head(),
               "date": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "splits": rs}
        p = X.ROOT / "results" / "v2" / (f"resplits_{a.model.replace('/', '_')}.json" if a.model else "resplits.json")
        p.write_text(json.dumps(out, indent=1), encoding="utf-8")
        print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
