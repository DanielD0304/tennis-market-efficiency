"""Tests für den Prototyp aus #144 mit erfundenen Daten."""
import math
from dataclasses import replace

import numpy as np
import pytest
from scipy.special import expit

from src.models.style_response import MODES, Match, StyleResponse
from src.player_style import SCALES

CENTER = np.array([0.08, 0.04, 0.62, 0.10, 0.30, 0.10])   # erfundene Mittelwerte
SC = np.array(SCALES)


def profile(z):
    return tuple(CENTER + np.asarray(z, dtype=float) * SC)


def simulate(seed, n, players, strength, effect, focus=None, focus_share=0.0):
    """Matches mit wechselnden Profilen; effect[p] ist die wahre Reaktion von p in z-Einheiten."""
    rng = np.random.default_rng(seed)
    out = []
    for day in range(n):
        if focus and rng.random() < focus_share:
            a = focus
            b = rng.choice([p for p in players if p != focus])
        else:
            a, b = rng.choice(players, size=2, replace=False)
        if rng.random() < 0.5:
            a, b = b, a
        za, zb = rng.normal(size=6), rng.normal(size=6)
        gap = strength[a] - strength[b]
        true = gap + effect.get(a, np.zeros(6)) @ zb - effect.get(b, np.zeros(6)) @ za
        out.append(Match(day, str(a), str(b), profile(za), profile(zb), 0.5 * gap,
                         int(rng.random() < expit(true))))
    return out


def swap(m):
    return Match(m.day, m.b, m.a, m.profile_b, m.profile_a, -m.elo_logit, 1 - m.won_a)


def log_loss(model, matches):
    return -np.mean([math.log(model.predict(m) if m.won_a else 1 - model.predict(m)) for m in matches])


def weak_data():
    players = [f'P{i}' for i in range(12)]
    rng = np.random.default_rng(1)
    strength = {p: rng.normal(0, 0.5) for p in players}
    effect = {'P0': np.array([-1.5, 0, 0, 0, 0, 0])}
    return simulate(2, 3000, players, strength, effect, focus='P0', focus_share=0.4)


@pytest.fixture(scope='module')
def weak():
    data = weak_data()
    return data, {mode: StyleResponse(mode).fit(data, 2200) for mode in MODES}


def test_unbekannter_modus():
    with pytest.raises(ValueError):
        StyleResponse('foo')


@pytest.mark.parametrize('mode', MODES)
def test_ab_symmetrie(weak, mode):
    data, models = weak
    for m in data[2200:2260]:
        assert models[mode].predict(m) + models[mode].predict(swap(m)) == pytest.approx(1.0, abs=1e-12)
        assert models[mode].uncertainty(m) == pytest.approx(models[mode].uncertainty(swap(m)))


def test_symmetrischer_fit():
    data = weak_data()[:600]
    swapped = [swap(m) if i % 2 else m for i, m in enumerate(data)]
    left = StyleResponse('individual').fit(data, 600)
    right = StyleResponse('individual').fit(swapped, 600)
    probe = data[-1]
    assert left.predict(probe) == pytest.approx(right.predict(probe), abs=1e-3)


def test_modi_schalten_anteile_ab(weak):
    _, models = weak
    assert np.all(models['strength'].common == 0)
    assert np.all(models['strength'].individual == 0)
    assert np.any(models['common'].common != 0)
    assert np.all(models['common'].individual == 0)
    assert models['strength'].uncertainty(weak[0][0]) == 0.0


def test_kaltstart_neutral(weak):
    _, models = weak
    model = models['individual']
    neutral = tuple(model.center)
    m = Match(9999, 'neu1', 'neu2', neutral, neutral, 0.3, 1)
    assert model.predict(m) == pytest.approx(expit(0.3))
    assert model.uncertainty(m) == pytest.approx(0.0)
    assert np.all(model.response('neu1') == 0)


def test_kaltstart_nur_gemeinsamer_anteil(weak):
    _, models = weak
    model = models['individual']
    za, zb = np.zeros(6), np.array([1.0, -0.5, 0, 0.2, 0, 0])
    m = Match(9999, 'neu1', 'neu2', tuple(model.center + za * SC), tuple(model.center + zb * SC), 0.1, 1)
    assert model.logit(m) == pytest.approx(0.1 + model.common @ (zb - za))
    assert model.uncertainty(m) == pytest.approx(0.08 * np.linalg.norm(zb))


def test_eingebaute_schwaeche_wird_gefunden(weak):
    data, models = weak
    d = models['individual'].response('P0')
    assert d[0] < 0
    assert abs(d[0]) == max(abs(d))
    p0 = [m for m in data[2200:] if 'P0' in (m.a, m.b)]
    assert len(p0) > 200
    loss = {mode: log_loss(models[mode], p0) for mode in MODES}
    assert loss['individual'] < loss['common']
    assert loss['individual'] < loss['strength']


def test_schrumpfung_und_unsicherheit():
    players = [f'P{i}' for i in range(10)] + ['VIEL', 'WENIG']
    strength = {p: 0.0 for p in players}
    weakness = np.array([-1.5, 0, 0, 0, 0, 0])
    effect = {'VIEL': weakness, 'WENIG': weakness}
    data = simulate(3, 1500, [p for p in players if p != 'WENIG'], strength, effect,
                    focus='VIEL', focus_share=0.3)
    data += [replace(m, day=1500 + i, a='WENIG') for i, m in enumerate(
        simulate(4, 6, players[:10], strength, {}))]
    model = StyleResponse('individual').fit(data, 10_000)
    viel, wenig = model.response('VIEL'), model.response('WENIG')
    assert viel[0] < 0
    assert abs(viel[0]) > 5 * abs(wenig[0])
    neutral = tuple(model.center)
    opponent = tuple(model.center + np.eye(6)[0] * SC)
    u_viel = model.uncertainty(Match(0, 'VIEL', 'P1', neutral, opponent, 0.0, 1))
    u_wenig = model.uncertainty(Match(0, 'WENIG', 'P1', neutral, opponent, 0.0, 1))
    u_neu = model.uncertainty(Match(0, 'NEU', 'P1', neutral, opponent, 0.0, 1))
    assert u_viel < u_wenig < u_neu + 1e-12
    assert u_neu == pytest.approx(0.08)


def test_reine_staerkeunterschiede():
    players = [f'P{i}' for i in range(10)]
    rng = np.random.default_rng(5)
    strength = {p: rng.normal(0, 0.7) for p in players}
    data = simulate(6, 2000, players, strength, {})
    ind = StyleResponse('individual').fit(data, 1600)
    base = StyleResponse('strength').fit(data, 1600)
    assert np.max(np.abs(ind.individual)) < 0.15
    diff = [abs(ind.predict(m) - base.predict(m)) for m in data[1600:]]
    assert np.mean(diff) < 0.05


def test_zukunft_aendert_fruehere_werte_nicht():
    data = weak_data()[:800]
    cutoff = 600
    changed = data[:cutoff] + [replace(m, won_a=1 - m.won_a, profile_b=profile(np.full(6, 3.0)))
                               for m in data[cutoff:]]
    probe = data[cutoff:cutoff + 50]
    for mode in MODES:
        left = StyleResponse(mode).fit(data, cutoff)
        right = StyleResponse(mode).fit(changed, cutoff)
        assert np.array_equal(left.center, right.center)
        assert [left.predict(m) for m in probe] == [right.predict(m) for m in probe]
        assert [left.uncertainty(m) for m in probe] == [right.uncertainty(m) for m in probe]


def test_ohne_trainingsdaten():
    m = Match(0, 'A', 'B', tuple(CENTER), tuple(CENTER), 0.2, 1)
    model = StyleResponse('individual').fit([m], 0)
    assert model.players == {}
    assert model.predict(m) == pytest.approx(expit(0.2))
    assert model.uncertainty(m) > 0


def test_leerer_refit_entfernt_spaetere_zentrierung():
    m = Match(3, 'A', 'B', tuple(CENTER), tuple(CENTER), 0.2, 1)
    model = StyleResponse().fit([m], 4)
    model.fit([m], 3)
    assert np.array_equal(model.center, np.zeros(6))
    assert model.uncertainty(m) == StyleResponse().uncertainty(m)
