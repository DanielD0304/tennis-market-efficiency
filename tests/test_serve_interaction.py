"""Funktionstests für den Prototyp Aufschlagstil mal Returnstil (#143). Nur erfundene Zeilen."""

import dataclasses
import random

import numpy as np
import pytest
from scipy.special import expit

from src.models import serve_interaction as si
from src.models.serve_interaction import Match, ServeInteraction


def _synthetic(interaction: float, seed: int = 0, n_players: int = 12, n_matches: int = 1200, total: int = 80):
    """Kleine erfundene Tour mit Stärke, Belag und optional einem Rang-1-Paarungsmuster."""
    rng = np.random.default_rng(seed)
    names = [f"P{i:02d}" for i in range(n_players)]
    serve = rng.normal(0.0, 0.3, n_players)
    ret = rng.normal(0.0, 0.3, n_players)
    u = rng.choice([-1.0, 1.0], n_players)
    v = rng.choice([-1.0, 1.0], n_players)
    base = {"Hard": 0.6, "Clay": 0.4}
    matches = []
    for day in range(1, n_matches + 1):
        i, j = rng.choice(n_players, 2, replace=False)
        surface = "Hard" if day % 2 else "Clay"
        won = []
        for s, r in ((i, j), (j, i)):
            z = base[surface] + serve[s] - ret[r] + interaction * u[s] * v[r]
            won.append(int(rng.binomial(total, expit(z))))
        matches.append(Match(day, names[i], names[j], surface, won[0], total, won[1], total))
    return matches, names, u, v


def _point_logloss(model, matches):
    loss, points = 0.0, 0
    for m in matches:
        pa, pb = model.predict(m.a, m.b, m.surface, day=m.day)
        for p, w, t in ((pa, m.won_a, m.total_a), (pb, m.won_b, m.total_b)):
            loss -= w * np.log(p) + (t - w) * np.log1p(-p)
            points += t
    return loss / points


SMALL = [
    Match(1, "A", "B", "Hard", 50, 80, 40, 75),
    Match(2, "B", "C", "Clay", 35, 70, 45, 72),
    Match(3, "A", "C", "Hard", 55, 82, 38, 70),
    Match(4, "C", "D", "Grass", 48, 66, 44, 69),
    Match(5, "D", "A", "Clay", 30, 64, 46, 71),
]


def test_match_ist_frozen():
    m = SMALL[0]
    with pytest.raises(dataclasses.FrozenInstanceError):
        m.day = 7
    assert m.walkover is False


def test_leere_historie_neutral_und_deterministisch():
    for dim in (0, 4):
        model = ServeInteraction(dim=dim, seed=0).fit([], cutoff=10)
        assert model.predict("A", "B", "Hard", day=10) == (0.5, 0.5)
        assert model.interaction("A", "B") == 0.0
        assert model.n_observations == 0


def test_predict_ohne_fit_und_vor_cutoff_verboten():
    model = ServeInteraction(dim=4)
    with pytest.raises(RuntimeError):
        model.predict("A", "B", "Hard", day=10)
    model.fit(SMALL, cutoff=6)
    with pytest.raises(ValueError):
        model.predict("A", "B", "Hard", day=5)
    model.predict("A", "B", "Hard", day=6)


def test_ungueltige_parameter():
    with pytest.raises(ValueError):
        ServeInteraction(dim=-1)
    with pytest.raises(ValueError):
        ServeInteraction(dim=4).fit(SMALL, cutoff=0)
    with pytest.raises(TypeError):
        ServeInteraction(dim=4).fit([("A", "B")], cutoff=6)
    with pytest.raises(TypeError):
        ServeInteraction(dim=4).fit([Match(1, "A", "B", "Hard", 1, 2, 1, 2, walkover="nein")], cutoff=6)


def test_gradient_stimmt_mit_finiten_differenzen():
    rng = np.random.default_rng(1)
    k, n, dim, obs = 2, 4, 3, 20
    srv = rng.integers(0, n, obs)
    ret = (srv + rng.integers(1, n, obs)) % n
    surf = rng.integers(0, k, obs)
    total = rng.integers(20, 90, obs).astype(float)
    won = np.floor(total * rng.uniform(0.3, 0.8, obs))
    theta = rng.normal(0.0, 0.3, k + 2 * n + 2 * n * dim)
    _, grad = si._objective(theta, srv, ret, surf, won, total, k, n, dim)
    eps = 1e-6
    num = np.array([
        (si._objective(theta + eps * e, srv, ret, surf, won, total, k, n, dim)[0]
         - si._objective(theta - eps * e, srv, ret, surf, won, total, k, n, dim)[0]) / (2 * eps)
        for e in np.eye(len(theta))
    ])
    np.testing.assert_allclose(grad, num, rtol=1e-5, atol=1e-4)


def test_invariant_gegen_reihenfolge_und_spielertausch():
    matches, names, _, _ = _synthetic(0.5, n_players=6, n_matches=200)
    swapped = [Match(m.day, m.b, m.a, m.surface, m.won_b, m.total_b, m.won_a, m.total_a) for m in matches]
    random.Random(3).shuffle(swapped)
    m1 = ServeInteraction(dim=4, seed=0).fit(matches, cutoff=201)
    m2 = ServeInteraction(dim=4, seed=0).fit(swapped, cutoff=201)
    for a in names:
        for b in names:
            if a == b:
                continue
            pa, pb = m1.predict(a, b, "Hard", day=201)
            qb, qa = m2.predict(b, a, "Hard", day=201)
            assert pa == pytest.approx(qa, abs=1e-12)
            assert pb == pytest.approx(qb, abs=1e-12)
            assert m1.interaction(a, b) == pytest.approx(m2.interaction(a, b), abs=1e-12)


def test_keine_leakage_aus_zukunft():
    matches, names, _, _ = _synthetic(0.5, n_players=6, n_matches=200)
    future_changed = [
        m if m.day < 150 else Match(m.day, m.a, m.b, m.surface, 0, 80, 80, 80) for m in matches
    ]
    extra = future_changed + [Match(150, "Neu", names[0], "Hard", 80, 80, 0, 80)]
    m1 = ServeInteraction(dim=4).fit(matches, cutoff=150)
    m2 = ServeInteraction(dim=4).fit(extra, cutoff=150)
    assert m2.counts["future"] == 51 + 1
    assert m1.players == m2.players
    for a in names:
        for b in names:
            if a != b:
                assert m1.predict(a, b, "Clay", day=150) == m2.predict(a, b, "Clay", day=150)
    assert m2.interaction("Neu", names[0]) == 0.0


def test_unbekannte_gegner_und_dim_null():
    model = ServeInteraction(dim=4).fit(SMALL, cutoff=6)
    assert model.interaction("A", "Z") == 0.0
    assert model.interaction("Z", "A") == 0.0
    pa, pz = model.predict("A", "Z", "Hard", day=6)
    assert 0.0 < pa < 1.0 and 0.0 < pz < 1.0
    # Unbekannter Belag: Mittel der Beläge, endlich.
    assert all(0.0 < p < 1.0 for p in model.predict("A", "B", "Carpet", day=6))
    zero = ServeInteraction(dim=0).fit(SMALL, cutoff=6)
    assert zero.interaction("A", "B") == 0.0
    assert zero.u.shape == (4, 0)


def test_ungueltige_zeilen_werden_gezaehlt_nicht_still_gelesen():
    bad = [
        Match(None, "A", "B", "Hard", 50, 80, 40, 75),        # unklarer Tag
        Match(0, "A", "B", "Hard", 50, 80, 40, 75),           # Tag nicht positiv
        Match(2, "A", "B", "Hard", None, None, None, None, walkover=True),
        Match(3, "A", "A", "Hard", 50, 80, 40, 75),           # gleicher Spieler
        Match(4, "A", "", "Hard", 50, 80, 40, 75),            # fehlender Name
        Match(5, "A", "B", "Hard", 90, 80, 40, 75),           # won > total
        Match(6, "A", "B", "Hard", 50, 80, None, 75),         # eine Richtung fehlt
        Match(7, "A", "B", "Hard", 0, 0, -1, 75),             # beide Richtungen ungültig
        Match(8, "A", "B", "Hard", True, 80, 40.0, 75),       # bool/float statt int
    ]
    model = ServeInteraction(dim=4).fit(bad, cutoff=100)
    assert model.counts == {"future": 0, "day": 2, "walkover": 1, "fields": 2, "stats": 6}
    # Gültig bleiben: Tag 5 Richtung B (40/75), Tag 6 Richtung A (50/80).
    assert model.n_observations == 2

    only_bad = ServeInteraction(dim=4).fit(bad[:5], cutoff=100)
    assert only_bad.n_observations == 0
    assert only_bad.predict("A", "B", "Hard", day=100) == (0.5, 0.5)


def test_speichern_und_laden(tmp_path):
    model = ServeInteraction(dim=4, seed=7).fit(SMALL, cutoff=6)
    path = tmp_path / "serve.json"
    model.save(path)
    loaded = ServeInteraction.load(path)
    assert loaded.cutoff == 6 and loaded.dim == 4 and loaded.seed == 7
    assert loaded.counts == model.counts
    for a in "ABCDZ":
        for b in "ABCDZ":
            if a != b:
                assert loaded.predict(a, b, "Hard", day=6) == model.predict(a, b, "Hard", day=6)
                assert loaded.interaction(a, b) == model.interaction(a, b)
    with pytest.raises(ValueError):
        ServeInteraction.from_dict({**model.to_dict(), "version": 99})


def test_refit_ohne_warmstart_deterministisch():
    m = ServeInteraction(dim=4, seed=0)
    m.fit(SMALL, cutoff=4)
    m.fit(SMALL, cutoff=6)
    fresh = ServeInteraction(dim=4, seed=0).fit(SMALL, cutoff=6)
    np.testing.assert_array_equal(m.u, fresh.u)
    np.testing.assert_array_equal(m.serve, fresh.serve)


def test_eingebautes_paarungsmuster_wird_wiedergefunden():
    matches, names, u, v = _synthetic(0.6, seed=0)
    train = [m for m in matches if m.day < 1001]
    test = [m for m in matches if m.day >= 1001]
    m4 = ServeInteraction(dim=4).fit(train, cutoff=1001)
    m0 = ServeInteraction(dim=0).fit(train, cutoff=1001)
    assert m4.converged and m0.converged
    learned, truth = [], []
    for i, a in enumerate(names):
        for j, b in enumerate(names):
            if i != j:
                learned.append(m4.interaction(a, b))
                truth.append(u[i] * v[j])
    assert np.corrcoef(learned, truth)[0, 1] > 0.9
    assert _point_logloss(m4, test) < _point_logloss(m0, test)


def test_reine_staerke_ohne_systematischen_zusatzgewinn():
    matches, names, _, _ = _synthetic(0.0, seed=1)
    train = [m for m in matches if m.day < 1001]
    test = [m for m in matches if m.day >= 1001]
    m4 = ServeInteraction(dim=4).fit(train, cutoff=1001)
    m0 = ServeInteraction(dim=0).fit(train, cutoff=1001)
    assert m4.converged and m0.converged
    biggest = max(abs(m4.interaction(a, b)) for a in names for b in names if a != b)
    assert biggest < 0.15
    assert _point_logloss(m4, test) > _point_logloss(m0, test) - 0.002
