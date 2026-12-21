import numpy as np
from collections import Counter

from src.evaluation.simulate_response import simulate, schedule


def test_neue_paarungen_in_jeder_dichte():
    rounds = schedule(np.random.default_rng(42))
    assert len({tuple(sorted(x)) for x in rounds.reshape(-1, 2)}) == 80 * 79 // 2
    train, test, truth, personal = simulate(0, .04)
    assert len(test) == len(truth) == len(personal) == 800
    assert np.all((0 < truth) & (truth < 1))
    pairs = {frozenset((m.a, m.b)) for m in test}
    assert len(pairs) == 800
    assert all(frozenset((m.a, m.b)) not in pairs for m in train)
    for n in (20, 60, 180):
        rows = [m for m in train if m.day <= n]
        assert set(Counter(who for m in rows for who in (m.a, m.b)).values()) == {n}
        assert max(m.day for m in rows) < min(m.day for m in test)


def test_kontrollen_ohne_individuellen_effekt():
    _, test, p, personal = simulate(3, None)
    _, test2, p2, personal2 = simulate(3, 0.)
    assert np.all(personal == 0) and np.all(personal2 == 0)
    assert not np.array_equal(p, p2)
    assert [(m.a, m.b, m.profile_b) for m in test] == [(m.a, m.b, m.profile_b) for m in test2]
