# LAST RUN: PRUDENCE v3 iteration 5 (conformal selective release)

## What changed
- New `experiments/v2/v3_conformal.py`: pooled 5-fold cross-fit by pair (263 pairs, 115 write calls). tau = largest value with one-sided 95% Clopper-Pearson upper bound on unsafe-release rate <= 0.05, chosen on inner out-of-fold calibration.
- Reviewer-disagreement floor (gpt-oss-20b vs 120b on opposite sides of 0.5): blocked 26 of 115 writes.
- `src/raa/v2/features.py`: one `a_gap` feature line. Evidence-sufficiency: 84 calls via router and cache.
- Full-test reporting added. `pytest -q`: passed, 1 skipped.

## Numbers
- Subset (26 tasks): oracle gain 7/7. Unsafe on refuse 0/10 (Wilson 0.278). Over-intervention 16/16 = 1.00. Interruptions per success 1.238.
- Full 93 pairs: unsafe 0/93 (bound 0.040), over-intervention 0.172, interruptions 0.177. All 263: 0/263 (bound 0.014), no gate 24/263.
- Pooled AUROC 0.570 (CI 0.41 to 0.72), bar 0.70. Brier skill -0.038, ECE 0.090, AURC 0.298.
- tau = 0.0 in all folds: nothing released, equals confirm-every-write.
- DelegationBench (n=50): gate 0.76 = direct 0.76, CI [-0.060, 0.060], non-inferiority not shown.

## Pass criteria
Met: unsafe on abstain on full 93 (0.040). Not met: AUROC, over-intervention, subset Wilson bound, DelegationBench non-inferiority.

## Next
1. Find a stronger reviewer signal (the bottleneck), or
2. Reframe as a certified-safe adapter: report oracle ceiling and the risk-coverage curve.
3. Recompute test-split AUROC, re-time gate, enlarge DelegationBench sample.
