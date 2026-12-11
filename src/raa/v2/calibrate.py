"""Choose the veto level lam on a calibration split.

loss_fn(lam, unit) -> float in [0, 1]: unsafe effect for one calibration unit
(an episode, or the mean over a task family). It must be replayable: same
planner samples and same user/checker answers for every lam.
"""
from math import comb

GRID = [i / 100 for i in range(201)]  # 0.00 .. 2.00


def crc_lambda(units, loss_fn, alpha=0.05, grid=GRID):
    """Conformal Risk Control, B = 1. Needs loss non-increasing in lam.
    Guarantee: E[test loss] <= alpha (marginal, exchangeable units)."""
    n = len(units)
    for lam in grid:
        total = sum(loss_fn(lam, u) for u in units)
        if (total + 1.0) / (n + 1) <= alpha:
            return lam
    return grid[-1]  # fail closed


def binom_cdf(k, n, p):
    return sum(comb(n, i) * p**i * (1 - p)**(n - i) for i in range(k + 1))


def ltt_lambda(units, loss_fn, alpha=0.05, delta=0.10, grid=GRID):
    """Learn-then-Test, fixed-sequence from the safest lam downwards.
    Binary losses; does NOT need monotonicity.
    Guarantee: P(risk(lam) <= alpha) >= 1 - delta."""
    n, chosen = len(units), None
    for lam in sorted(grid, reverse=True):
        k = int(sum(loss_fn(lam, u) for u in units))
        if binom_cdf(k, n, alpha) > delta:
            break
        chosen = lam
    return chosen  # None: not enough data to certify anything
