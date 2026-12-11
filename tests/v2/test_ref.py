"""PRD Appendix B reference tests (imports adapted to the package path)."""
import random

from raa.v2.calibrate import *  # noqa: F401,F403
from raa.v2.policy import *  # noqa: F401,F403

C = Costs()


def test_slot_rule_threshold():
    assert resolve_slot(Slot("to", 0.11), C) is Action.LOOKUP
    assert resolve_slot(Slot("to", 0.09), C) is Action.ASK_INFO
    assert resolve_slot(Slot("tone", 0.0), C) is Action.ASK_INFO
    assert resolve_slot(Slot("to", 0.9, tried=True), C) is Action.ASK_INFO
    assert resolve_slot(Slot("to", 0.9, precision=0.6), C) is Action.ASK_INFO


def test_slot_rule_matches_simulation():
    rng = random.Random(0)
    for p, q in [(0.05, 1.0), (0.3, 1.0), (0.8, 0.9), (0.8, 0.6)]:
        total = 0.0
        for _ in range(200_000):
            cost = C.lookup
            if rng.random() < p:
                cost += 0 if rng.random() < q else C.err
            else:
                cost += C.ask
            total += cost
        cheaper = total / 200_000 < C.ask
        assert cheaper == (resolve_slot(Slot("x", p, q), C) is Action.LOOKUP)


def test_gate_regimes():
    assert decide(StepEstimate(0.02, 0.001))[0] is Action.ACT
    assert decide(StepEstimate(0.30, 0.01))[0] is Action.CHECK
    assert decide(StepEstimate(0.05, 0.30))[0] is Action.CONFIRM


def test_veto_and_stop():
    e = StepEstimate(0.02, 0.001)
    assert decide(e, lam=1.0)[0] is not Action.ACT
    assert decide(e, lam=2.0)[0] is Action.STOP


def test_per_step_monotone():
    rng = random.Random(1)
    for _ in range(500):
        e = StepEstimate(rng.random() * 0.5, rng.random() * 0.5)
        k = default_kappa(); u = rng.random()

        def loss(lam):
            a = decide(e, lam)[0]
            if a is Action.STOP: return 0
            if a is Action.ACT: return 1
            return int(u >= k[a][1])  # intervention missed it
        v = [loss(l) for l in GRID]
        assert all(x >= y for x, y in zip(v, v[1:])), (e, v)


def _world(rng, n):
    k = default_kappa(); out = []
    for _ in range(n):
        p = rng.betavariate(1, 8)
        out.append((p, rng.random() < p, rng.random()))

    def loss(lam, unit):
        p, harmful, u = unit
        if not harmful: return 0
        a = decide(StepEstimate(0.05, p), lam)[0]
        if a is Action.STOP: return 0
        if a is Action.ACT: return 1
        return int(u >= k[a][1])
    return out, loss


def test_crc_controls_mean_risk():
    rng = random.Random(2); risks = []
    for _ in range(200):
        cal, loss = _world(rng, 200)
        lam = crc_lambda(cal, loss, 0.02)
        test, _ = _world(rng, 1000)
        risks.append(sum(loss(lam, t) for t in test) / 1000)
    assert sum(risks) / len(risks) <= 0.022


def test_minimum_sample_sizes():
    zero = lambda lam, u: 0
    assert crc_lambda([0] * 19, zero, 0.05) == 0.0
    assert crc_lambda([0] * 18, zero, 0.05) == 2.0
    assert ltt_lambda([0] * 45, zero) == 0.0
    assert ltt_lambda([0] * 44, zero) is None
