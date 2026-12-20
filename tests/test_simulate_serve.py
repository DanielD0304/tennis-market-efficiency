"""Unabhängige Kontrollen für die synthetischen Spielpläne aus #143."""
from dataclasses import replace
from itertools import combinations

import numpy as np
import pytest

from src.evaluation.simulate_serve import PLAYERS, TRAIN_ROUNDS, evaluate, point_loss, simulate


def test_unseen_matchups_and_frozen_test_block():
    sparse = simulate(1, 0.32, 1)
    dense = simulate(1, 0.32, 4)
    assert sparse.train == dense.train[:len(sparse.train)]
    assert [replace(m, day=0) for m in sparse.test] == [replace(m, day=0) for m in dense.test]
    assert len(sparse.train) == TRAIN_ROUNDS * PLAYERS // 2
    assert dense.train[-1].day < dense.test[0].day
    names = set(dense.placebo)
    assert len(names) == PLAYERS and names == set(dense.placebo.values())
    assert all(a != b for a, b in dense.placebo.items())
    pairs = [tuple(sorted((m.a, m.b))) for m in sparse.train + sparse.test]
    assert sorted(pairs) == list(combinations(sorted(names), 2))
    assert {p for m in sparse.train for p in (m.a, m.b)} == names


def test_binomial_loss_weights_individual_points():
    logits = np.log([3., 1 / 3])
    actual = point_loss(np.array([2, 1]), np.array([3, 5]), logits)
    assert actual == pytest.approx(-(6 * np.log(0.75) + 2 * np.log(0.25)) / 8)


def test_known_matchup_signal_transfers_to_new_pairs():
    result = evaluate(simulate(2, 0.32, 4), 2)
    assert result['correlation'] > 0
    assert result['full'] < min(result['strength'], result['without'], result['shuffled'])


def test_null_has_no_hidden_interaction():
    world = simulate(0, 0., 1)
    assert not any(world.truth.values())
    result = evaluate(world, 0)
    assert np.isnan(result['correlation'])
    assert all(np.isfinite(result[key]) for key in ('full', 'strength', 'without', 'shuffled'))
