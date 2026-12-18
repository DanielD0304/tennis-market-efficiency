"""
Kaltstart für Elo2 (#50, src/cold_start.py) und die Feature-Gruppe 'cold'. Nur erfundene Daten.

Die allgemeinen Gruppen-Tests in tests/test_features.py laufen über alle GROUPS, also auch über 'cold', dort aber
ohne gelerntes Start-Modell (zu wenige Spieler). Hier dieselben Eigenschaften mit kleinem Ziel und wenigen nötigen
Zielen, damit der Kaltstart wirklich greift.
"""
import math
import random

import numpy as np
import pandas as pd
import pytest

from src import cold_start
from src.cold_start import (FEATURE_NAMES, ColdElo2, StartModel, cold_elo2_probs, context, is_qualifying,
                            log_loss_table, weights_frame)
from src.elo import ELO2_PARAMS, Elo2, elo2_features
from src.evaluation.predictors import MODEL_COLUMNS, prepare_matches
from src.feature_groups import GROUP_PLAYER_FEATURES, GROUPS
from src.features import KEY_COLUMNS, FeatureBuilder, feature_table
from tests.test_evaluation import synthetic_matches

COLD = ('cold',)
TIERS = {'main': (1.5, 30), 'challenger': (0.0, 250), 'itf': (-1.5, 900)}  # Stärke, typischer Rang


def debut_matches(years=(2018, 2019), per_month=36, seed=5):
    """
    Spieler steigen laufend ein, starke auf der Haupttour, schwache bei ITF. Gegner kommen aus allen Leveln, das Level
    des Matches ist das eines der beiden (zufällig), so trennt das Elo die Stufen. Rang passt zur Stärke, bei ITF
    fehlt er oft. Damit lohnt sich ein Start aus Level und Rang.
    """
    rng = random.Random(seed)
    pool, tier = [], {}
    skill, rank, dob = {}, {}, {}
    rows, k = [], 0
    for year in years:
        for month in range(1, 13):
            for lv, (mu, r) in TIERS.items():
                for _ in range(2):  # zwei Neulinge je Level und Monat
                    name = f"{lv[:1].upper()}{k:03d}"
                    k += 1
                    skill[name] = rng.gauss(mu, 0.4)
                    rank[name] = max(1, int(r * math.exp(-0.5 * (skill[name] - mu)) * rng.uniform(0.7, 1.3)))
                    dob[name] = f"{rng.randint(1995, 2003)}0101"
                    pool.append(name)
                    tier[name] = lv
            for i in range(per_month):
                a, b = rng.sample(pool[-30:], 2)
                lv = tier[rng.choice((a, b))]
                p_a = 1 / (1 + math.exp(-(skill[a] - skill[b])))
                w, l = (a, b) if rng.random() < p_a else (b, a)
                day = f"{year}{month:02d}{1 + i % 28:02d}"
                missing = lv == 'itf' and rng.random() < 0.3
                rows.append({
                    'tour': 'atp', 'level': lv, 'tourney_id': f"{year}-{month}-{lv}", 'tourney_name': f"{lv} {month}",
                    'tourney_level': {'main': 'A', 'challenger': 'C', 'itf': '25'}[lv], 'surface': 'Hard',
                    'tourney_date': day, 'match_date': day, 'match_num': i, 'best_of': 3,
                    'round': 'Q1' if rng.random() < 0.3 else 'R32',
                    'winner_name': w, 'loser_name': l,
                    'winner_rank': np.nan if missing else rank[w], 'loser_rank': np.nan if missing else rank[l],
                    'winner_dob': dob[w], 'loser_dob': dob[l], 'score': '6-4 6-4', 'status': 'completed',
                })
    return pd.DataFrame(rows)


@pytest.fixture
def learn_fast(monkeypatch):
    """Kleines Ziel, wenige nötige Ziele: der Kaltstart greift schon auf den erfundenen Daten."""
    monkeypatch.setattr(cold_start, 'COLD_TARGET_MATCHES', 4)
    monkeypatch.setattr(cold_start, 'COLD_MIN_SAMPLES', 8)
    monkeypatch.setattr(cold_start, 'COLD_RIDGE', 2.0)


@pytest.fixture(scope="module")
def raw():
    return debut_matches()


def _table(df):
    return feature_table(prepare_matches(df), groups=COLD).set_index('match_id')


def _values(t):
    return t.drop(columns=[c for c in KEY_COLUMNS if c in t.columns]).astype(float)


# ------------------------------------------------------------------ Bausteine

def test_context_cells_rank_and_age():
    x = dict(zip(FEATURE_NAMES, context('itf', 'Q2', np.nan, None)))
    assert x['itf_q'] == 1 and x['itf_no_rank'] == 1 and x['no_age'] == 1 and x['itf_log_rank'] == 0
    x = dict(zip(FEATURE_NAMES, context('main', 'R128', 300, 50.0)))
    assert x['main_md'] == 1 and x['main_log_rank'] == pytest.approx(0) and x['age'] == pytest.approx(18.0)
    assert dict(zip(FEATURE_NAMES, context('challenger', 'R32', 9999, 20.0)))['challenger_no_rank'] == 1
    assert dict(zip(FEATURE_NAMES, context('unbekannt', 'R32', 10, 20.0)))['main_md'] == 1
    assert is_qualifying('q3') and not is_qualifying('R32') and not is_qualifying(None)


def test_quarterfinal_is_not_qualifying():
    # 'QF' beginnt mit Q, ist aber das Viertelfinale; Quali-Runden heißen Q1, Q2, Q3, Q4
    assert not is_qualifying('QF')


def test_start_model_prior_and_learning():
    m = StartModel(ridge=1.0, min_samples=4)
    x_main, x_itf = context('main', 'R32', 50, 24.0), context('itf', 'R32', np.nan, 19.0)
    assert m.predict(x_main) == 1500  # zu wenige Ziele
    for _ in range(5):
        m.add(x_main, 1800.0)
        m.add(x_itf, 1300.0)
    assert m.predict(x_main) > 1700 and m.predict(x_itf) < 1400
    assert cold_start.COLD_CLIP[0] <= m.predict(context('itf', 'Q1', np.nan, 40.0)) <= cold_start.COLD_CLIP[1]


def test_elo2_unchanged_by_hook():
    """Der Start-Hook in Elo2 ändert das Standard-Elo2 nicht: ColdElo2 ohne gelerntes Modell rechnet genauso."""
    df = synthetic_matches(years=(2020,), per_month=20, n_players=12, seed=4)
    res, _ = cold_elo2_probs(df, min_samples=10 ** 9)
    np.testing.assert_allclose(res['p_elo2'], res['p_cold'])
    np.testing.assert_allclose(res['p_elo2'], elo2_features(df)['elo2_p_winner'])
    assert Elo2().start('atp', 'x') == ELO2_PARAMS['atp'].start


def test_cold_start_learns_level(raw, learn_fast):
    res, cold = cold_elo2_probs(raw)
    model = cold.models['atp']
    s_main = model.predict(context('main', 'R32', 30, 22.0))
    s_ch = model.predict(context('challenger', 'R32', 250, 22.0))
    s_itf = model.predict(context('itf', 'R32', np.nan, 22.0))
    assert s_main > s_ch > s_itf
    assert list(weights_frame(cold).index) == FEATURE_NAMES + ['n_ziele']
    assert cold.models['atp'].n > 20
    table = log_loss_table(res, 2019, 2019)
    row = table.set_index('schnitt').loc['alle']
    assert row['kalt'] < row['elo2']  # Debütanten mit Start aus dem Level werden besser vorhergesagt
    assert {'level=itf', 'karriere=0-4'} <= set(table['schnitt'])


# ------------------------------------------------------------------ Gruppe 'cold'

def test_cold_group_without_learning_equals_elo2():
    """Ohne gelerntes Start-Modell ist die Gruppe genau das Standard-Elo2 aus prepare_matches."""
    m = prepare_matches(synthetic_matches(years=(2020,), per_month=20, n_players=12, seed=4))
    t = feature_table(m, groups=COLD)
    np.testing.assert_allclose(t['elo2c_a'], m['elo2_a'])
    np.testing.assert_allclose(t['elo2c_mix_b'], m['elo2_mix_b'])
    np.testing.assert_allclose(t['elo2c_prob_a'], m['elo2_prob_a'])
    assert (t['elo2c_start_a'] == 1500).all()


def test_cold_group_values(raw, learn_fast):
    t = _table(raw)
    m = prepare_matches(raw).set_index('match_id')
    level = m.loc[t.index, 'level']
    first_main = t[(level == 'main') & (t['date'].dt.year == 2019)]['elo2c_start_a']
    first_itf = t[(level == 'itf') & (t['date'].dt.year == 2019)]['elo2c_start_a']
    assert first_main.mean() > 1500 > first_itf.mean()
    assert t['elo2c_prob_a'].between(0, 1).all()
    assert list(t.columns[-len(GROUPS['cold']):]) == GROUPS['cold']


def test_cold_truncation_does_not_change_features(raw, learn_fast):
    full = _table(raw)
    early = _table(raw[raw['match_date'] < '20190615'])
    pd.testing.assert_frame_equal(_values(full.loc[early.index]), _values(early))


def test_cold_outcome_does_not_leak(raw, learn_fast):
    order = prepare_matches(raw)
    k = len(order) // 2
    later = set(zip(order.loc[k:, 'tourney_id'], order.loc[k:, 'match_num']))
    sel = np.array([(t, n) in later for t, n in zip(raw['tourney_id'], raw['match_num'])])
    changed = raw.copy()
    for w, l in (('winner_name', 'loser_name'), ('winner_rank', 'loser_rank'), ('winner_dob', 'loser_dob')):
        changed.loc[sel, [w, l]] = raw.loc[sel, [l, w]].to_numpy()
    changed.loc[sel, 'score'] = '6-0 6-0'

    def by_match(df):
        m = prepare_matches(df)
        t = feature_table(m, groups=COLD)
        return {(tid, num): row for tid, num, row in zip(m['tourney_id'], m['match_num'], t.to_dict('records'))}

    a, b = by_match(raw), by_match(changed)
    for key in list(zip(order['tourney_id'], order['match_num']))[:k + 1]:
        mine, other = a[key], b[key]
        same = mine['player_a'] == other['player_a']
        for f in GROUP_PLAYER_FEATURES['cold']:
            expected = mine[f'{f}_a'] if same else mine[f'{f}_b']
            assert other[f'{f}_a'] == pytest.approx(expected, abs=1e-6), (key, f)
        expected = mine['elo2c_prob_a'] if same else 1 - mine['elo2c_prob_a']
        assert other['elo2c_prob_a'] == pytest.approx(expected, abs=1e-9), key
    late = list(zip(order['tourney_id'], order['match_num']))[-1]
    assert a[late]['elo2c_a'] != pytest.approx(b[late]['elo2c_a'], abs=1e-6) or \
        a[late]['elo2c_b'] != pytest.approx(b[late]['elo2c_b'], abs=1e-6)


def test_cold_builder_row_matches_table(raw, learn_fast):
    """FeatureBuilder.row (Live-Pfad) liefert dieselben Werte wie die Tabelle, auch für Debütanten."""
    m = prepare_matches(raw)
    table = feature_table(m, groups=COLD)
    records = m.to_dict('records')
    builder = FeatureBuilder(COLD)
    for rec in records[:-40]:
        builder.update(rec)
    for i in range(len(records) - 40, len(records)):
        row = builder.row(records[i])
        for c in GROUPS['cold']:
            assert row[c] == pytest.approx(table.iloc[i][c], abs=1e-9), (i, c)
        builder.update(records[i])


def test_cold_group_on_slim_matches(raw, learn_fast):
    """Backtest und Runner laden mit MODEL_COLUMNS (#80): Level, Runde, Rang und Geburtsdatum müssen bleiben."""
    from src.models.gbdt import FEATURES, gbdt_table, parse_variant
    slim = gbdt_table(prepare_matches(raw, columns=MODEL_COLUMNS), groups=COLD)
    full = gbdt_table(prepare_matches(raw), groups=COLD)
    pd.testing.assert_frame_equal(slim[GROUPS['cold']], full[GROUPS['cold']])
    assert slim['elo2c_start_a'].nunique() > 3
    pd.testing.assert_frame_equal(slim[FEATURES], gbdt_table(prepare_matches(raw, columns=MODEL_COLUMNS))[FEATURES])
    assert parse_variant('gbdt.cold')[0] == ('cold',)
    assert parse_variant('gbdt.elox.cold')[0] == ('elox', 'cold')
    # Seit #47 (18.12.2026) liegt 'gbdt.cold' auf dem Standardmodell der Tour, 'gbdt.plain.cold' ohne Standardgruppen
    from src.feature_groups import default_groups
    from src.models.gbdt import variant_groups
    for tour in ('atp', 'wta'):
        assert set(variant_groups('gbdt.cold', tour)) == set(default_groups(tour)) | {'cold'}
        assert variant_groups('gbdt.plain.cold', tour) == ('cold',)


def test_cold_elo2_class_reads_only():
    """values_for ändert den Zustand nicht, erst observe_match schreibt Start und Ergebnis ein."""
    cold = ColdElo2(target=1, min_samples=1, ridge=1.0)
    x, y = context('main', 'R32', 20, 25.0), context('itf', 'R32', np.nan, 18.0)
    cold.values_for('atp', 'A', 'B', 'Hard', 3, x, y)
    assert not cold.starts and not cold.n
    cold.observe_match('atp', 'A', 'B', 'Hard', x, y)
    assert cold.starts[('atp', 'A')] == 1500 and cold.models['atp'].n == 2
    assert cold.values_for('atp', 'C', 'D', 'Hard', 3, x, x)[0][2] != 1500  # neuer Spieler: gelernter Start
