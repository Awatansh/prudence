"""M5/M6 plumbing: splits are disjoint and seeded, the frozen config parses, CRC/LTT pick a safe lambda on a toy loss."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments" / "v2"))
pytest.importorskip("yaml")
import v2exp as X  # noqa: E402
from raa.v2.calibrate import crc_lambda, ltt_lambda  # noqa: E402


def test_splits_disjoint_seeded_and_sized():
    ids = [f"p{i}" for i in range(100)]
    a, b = X.split_pairs(ids, 1), X.split_pairs(ids, 1)
    assert a == b and X.split_pairs(ids, 2) != a
    assert sum(map(len, a.values())) == 100 and not set(a["train"]) & set(a["cal"]) | set(a["cal"]) & set(a["test"])
    assert (len(a["train"]), len(a["cal"]), len(a["test"])) == (25, 40, 35)


def test_frozen_config_grid_and_costs():
    assert X.GRID[0] == 0.0 and X.GRID[-1] == 2.0 and len(X.GRID) == 41
    assert X.CFG["alpha"] == 0.10 and X.COSTS.harm == 20.0


def test_crc_ltt_toy_loss():
    units = list(range(100))
    loss = lambda lam, u: float(u < 30 and lam < 0.5)  # noqa: E731  non-increasing in lam
    assert crc_lambda(units, loss, 0.1, X.GRID) == 0.5
    assert ltt_lambda(units, loss, 0.1, 0.1, X.GRID) <= 0.5
