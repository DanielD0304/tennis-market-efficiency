"""
Längere Historie und Elo2-Sätze als Variante (src/history.py, #53). Nur erfundene Matches.

Wie bei den Feature-Gruppen (tests/test_features.py): Die Tabelle einer Variante mit eigenem Datenstand darf nur
Matches vor der Zeile sehen (Abschneiden, Ergebnis), der Live-Zustand (Elo2, FeatureBuilder) gibt dieselben Werte wie
die Tabelle, und die Basis bleibt bitgleich.
"""
import json

import numpy as np
import pandas as pd
import pytest

from src import history
from src.chronology import chronological
from src.elo import ELO2_PARAMS, Elo2, Elo2Params
from src.evaluation import experiment
from src.evaluation.predictors import MODEL_COLUMNS, make_predictors, prepare_matches
from src.features import FeatureBuilder
from src.history import Recipe, prepare_recipes, recipe_of, split_recipe
from src.models.gbdt import FEATURES, gbdt_table
from tests.test_evaluation import synthetic_matches


@pytest.fixture(scope='module')
def raw():
    return synthetic_matches(years=(2017, 2018, 2019), per_month=20, n_players=16, seed=5)


def _table(prepared):
    t = gbdt_table(prepared).set_index('match_id')
    return t[~t.index.duplicated()]


# ------------------------------------------------------------------ Namen und Rezepte

def test_recipe_from_variant_names():
    assert recipe_of('gbdt') == Recipe() and not Recipe()
    assert recipe_of('gbdt:history=2005') == Recipe(history=2005)
    assert recipe_of('gbdt.serve:history=2005:elo2=h2005:seed=1') == Recipe(2005, 'h2005')
    assert recipe_of('gbdt:seed=1') == Recipe()
    # --params gelten für Varianten, nie für die Basis
    assert recipe_of('gbdt:seed=1', {'history': 2005}) == Recipe(history=2005)
    assert recipe_of('gbdt', {'history': 2005}) == Recipe()
    assert split_recipe({'history': 2005, 'num_leaves': 31}) == (Recipe(history=2005), {'num_leaves': 31})
    assert Recipe(2005, 'h2005').tag == 'h2005_elo2-h2005' and Recipe().tag == 'basis'


def test_recipe_validation():
    assert Recipe(history=2005).validate(2015) == Recipe(history=2005)
    with pytest.raises(ValueError, match='nach --data-start'):
        Recipe(history=2017).validate(2015)
    with pytest.raises(ValueError, match='unbekannter Elo2-Satz'):
        Recipe(elo2='gibtsnicht').validate(2015)
    assert Recipe(elo2='standard').elo2_params() is ELO2_PARAMS


def test_experiment_args_check_recipes():
    args = experiment.parse_args(['--variants', 'gbdt:history=2005', '--issue', '53'])
    assert args.recipes == [Recipe(history=2005)]
    assert experiment.parse_args(['--variants', 'gbdt:seed=1', '--issue', '53']).recipes == []
    for bad in ('gbdt:history=2016', 'gbdt:elo2=gibtsnicht'):
        with pytest.raises(SystemExit):
            experiment.parse_args(['--variants', bad, '--issue', '53'])


def test_make_gbdt_keeps_recipe_out_of_lightgbm():
    base, var = make_predictors(['gbdt', 'gbdt:history=2005:seed=2'])[1:]
    assert base.recipe == Recipe() and var.recipe == Recipe(history=2005)
    assert 'history' not in var.params.extra and var.params.seed == 2
    # Ohne eigenen Datenstand läuft die Variante nicht still als Basis
    with pytest.raises(RuntimeError, match='eigenen Datenstand'):
        var.prepare(prepare_matches(synthetic_matches(years=(2019,), per_month=5)))


# ------------------------------------------------------------------ Datenstand

def test_base_is_unchanged(raw):
    sources = prepare_recipes(raw, [Recipe(history=2017)], 2018)
    ref = prepare_matches(raw[raw['tourney_date'].str[:4].astype(int) >= 2018].reset_index(drop=True),
                          columns=MODEL_COLUMNS)
    pd.testing.assert_frame_equal(sources[Recipe()], ref)
    assert sources[Recipe(history=2017)]['year'].min() == 2017


def test_history_without_earlier_data_is_identical(raw):
    late = raw[raw['tourney_date'] >= '20180101'].reset_index(drop=True)
    sources = prepare_recipes(late, [Recipe(history=2017)], 2018)
    pd.testing.assert_frame_equal(_table(sources[Recipe(history=2017)]), _table(sources[Recipe()]))


def test_history_warms_ratings(raw):
    sources = prepare_recipes(raw, [Recipe(history=2017)], 2018)
    base, var = _table(sources[Recipe()]), _table(sources[Recipe(history=2017)])
    assert base.index.isin(var.index).all()
    var = var.loc[base.index]
    first = base['date'] == base['date'].min()
    assert (base.loc[first, 'elo2_n_a'] == 0).all() and (var.loc[first, 'elo2_n_a'] > 0).all()
    assert (base.loc[first, 'elo2_a'] == 1500).all() and (var.loc[first, 'elo2_a'] != 1500).any()
    assert not np.allclose(base['elo_prob_a'], var['elo_prob_a'])


def test_elo2_set_changes_only_elo2(raw, monkeypatch):
    other = Elo2Params(c=400.0, s=0.6, surface_weight=0.0)
    monkeypatch.setitem(history.ELO2_SETS, 'test', {'atp': other})
    sources = prepare_recipes(raw, [Recipe(elo2='test')], 2017)
    base, var = _table(sources[Recipe()]), _table(sources[Recipe(elo2='test')])
    elo2 = [c for c in FEATURES if c.startswith('elo2')]
    pd.testing.assert_frame_equal(var[[c for c in FEATURES if c not in elo2]], base[[c for c in FEATURES
                                                                                    if c not in elo2]])
    assert not np.allclose(var['elo2_prob_a'], base['elo2_prob_a'])
    monkeypatch.setitem(history.ELO2_SETS, 'nur_wta', {'wta': other})
    with pytest.raises(ValueError, match='kein Satz für atp'):
        prepare_recipes(raw, [Recipe(elo2='nur_wta')], 2017)


# ------------------------------------------------------------------ kein Blick in die Zukunft

def _variant_table(df):
    return _table(prepare_recipes(df, [Recipe(history=2017)], 2018)[Recipe(history=2017)])


def test_history_truncation_does_not_change_features(raw):
    full = _variant_table(raw)
    early = _variant_table(raw[raw['match_date'] < '20180615'])
    cols = [c for c in full.columns if c not in ('date', 'label', 'player_a', 'player_b', 'tour', 'level', 'year')
            and pd.api.types.is_numeric_dtype(full[c])]
    pd.testing.assert_frame_equal(full.loc[early.index, cols], early[cols])


def test_history_outcome_does_not_leak(raw):
    order = prepare_matches(raw)
    k = len(order) * 2 // 3  # im Jahr der Basis
    later = set(zip(order.loc[k:, 'tourney_id'], order.loc[k:, 'match_num']))
    sel = np.array([(t, n) in later for t, n in zip(raw['tourney_id'], raw['match_num'])])
    flipped = raw.copy()
    for w, l in (('winner_name', 'loser_name'), ('winner_rank', 'loser_rank'), ('PSW', 'PSL'), ('B365W', 'B365L'),
                 ('AvgW', 'AvgL')):
        flipped.loc[sel, [w, l]] = raw.loc[sel, [l, w]].to_numpy()

    def by_match(df):
        m = prepare_recipes(df, [Recipe(history=2017)], 2018)[Recipe(history=2017)]
        t = gbdt_table(m)
        return {(tid, num): row for tid, num, row in zip(m['tourney_id'], m['match_num'], t.to_dict('records'))}

    a, b = by_match(raw), by_match(flipped)
    keys = list(zip(order['tourney_id'], order['match_num']))[:k + 1]
    checked = 0
    for key in keys:
        if key not in a:
            continue
        mine, other = a[key], b[key]
        same = mine['player_a'] == other['player_a']
        for f in ('elo2', 'elo2_n', 'elo2_mix', 'elo'):
            expected = mine[f'{f}_a'] if same else mine[f'{f}_b']
            assert other[f'{f}_a'] == pytest.approx(expected), (key, f)
        checked += 1
    assert checked > 100
    late = list(zip(order['tourney_id'], order['match_num']))[-1]
    assert (a[late]['elo2_a'], a[late]['elo2_b']) != pytest.approx((b[late]['elo2_a'], b[late]['elo2_b']))


def test_live_state_matches_table(raw):
    """Elo2 und FeatureBuilder, Zug um Zug ab 2017 gefüttert (wie predict.py mit data_years_start = 2017), geben die
    Werte der Variantentabelle."""
    m = prepare_recipes(raw, [Recipe(history=2017)], 2018)[Recipe(history=2017)]
    table = gbdt_table(m)
    elo, builder = Elo2(), FeatureBuilder()
    records = m.to_dict('records')
    for rec in records[:-1]:
        builder.update(rec)
    ordered = chronological(raw).to_dict('records')
    last = records[-1]
    assert (ordered[-1]['tourney_id'], ordered[-1]['match_num']) == (last['tourney_id'], last['match_num'])
    for row in ordered[:-1]:
        elo.observe(row, 'atp')
    overall, _, _, n = elo.rating('atp', last['player_a'], last['surface'])
    assert table.iloc[-1]['elo2_a'] == pytest.approx(overall) and table.iloc[-1]['elo2_n_a'] == n
    row = builder.row(last)
    for c in ('elo_a', 'n_matches_a', 'win_rate_a', 'h2h_pct_a'):
        assert row[c] == pytest.approx(table.iloc[-1][c], nan_ok=True), c


# ------------------------------------------------------------------ im Experiment-Runner

def _shrink(preds):
    for p in preds:
        if hasattr(p, 'shared'):
            p.min_train, p.params.max_rounds = 300, 40
    return preds


def test_run_tour_with_history(monkeypatch):
    pytest.importorskip('lightgbm')
    raw = synthetic_matches(years=(2017, 2018, 2019, 2020), per_month=25, n_players=24, seed=2)
    monkeypatch.setattr(experiment, 'make_predictors', lambda *a, **k: _shrink(make_predictors(*a, **k)))
    quiet = dict(refit='year', n_boot=50, log=lambda *a: None)
    with pytest.raises(ValueError, match='data_start'):
        experiment.run_tour(raw, ['gbdt:history=2017'], (2020, 2020), **quiet)
    preds, table, predictors = experiment.run_tour(raw, ['gbdt:history=2017', 'gbdt:seed=1'], (2020, 2020),
                                                   data_start=2018, **quiet)
    base, var, seed = (next(p for p in predictors if p.name == n) for n in ('gbdt', 'gbdt:history=2017',
                                                                              'gbdt:seed=1'))
    assert var.shared is not base.shared and seed.shared is base.shared
    assert var.shared.source['year'].min() == 2017 and base.table['date'].dt.year.min() == 2018
    # gleiche Trainingsmenge (nur ab data_start), andere Vorgeschichte
    assert var.fits[0]['n'] == base.fits[0]['n']
    assert preds['p_gbdt:history=2017'].notna().mean() > 0.95
    assert not np.allclose(preds['p_gbdt'], preds['p_gbdt:history=2017'])
    assert 'gbdt:history=2017' in set(table['model'])
    # Die Basis ist dieselbe wie in einem Lauf ohne Rezept-Variante
    alone, _, _ = experiment.run_tour(raw[raw['tourney_date'] >= '20180101'], ['gbdt:seed=1'], (2020, 2020), **quiet)
    np.testing.assert_allclose(preds['p_gbdt'].to_numpy(), alone['p_gbdt'].to_numpy(), rtol=0, atol=1e-12)


def test_load_recipes_needs_early_data(raw, monkeypatch):
    import src.data_loader as dl
    monkeypatch.setattr(dl, 'load_matches', lambda first_year=None, **k: raw[raw['tourney_date'] >= '20180101'])
    with pytest.raises(ValueError, match='update_data --first-year 2017'):
        history.load_recipes('atp', [Recipe(history=2017)], 2018, 2019, log=lambda *a: None)
    monkeypatch.setattr(dl, 'load_matches', lambda first_year=None, **k: raw)
    out = history.load_recipes('atp', [Recipe(history=2017)], 2018, 2019, log=lambda *a: None)
    assert set(out) == {Recipe(), Recipe(history=2017)}


# ------------------------------------------------------------------ Abstimmen und Daten laden

def test_tune_reports_levels(raw):
    df = raw.copy()
    df['level'] = np.where(np.arange(len(df)) % 3 == 0, 'itf', 'main')
    grid = {'c': (100.0, 250.0), 's': (0.3,), 'ret_weight': (1.0,), 'slam_k': (1.0,), 'surface_weight': (0.0, 0.5),
            'bo5': (False,)}
    out = history.tune(df, 2019, 2019, grid=grid, log=lambda *a: None)
    assert len(out) == 4 and out['log_loss'].is_monotonic_increasing
    assert out['log_loss_main'].notna().all() and out['log_loss_challenger'].isna().all()
    p = history.best_params(out)
    assert isinstance(p, Elo2Params) and p.c in (100.0, 250.0)
    with pytest.raises(AssertionError):
        history.tune(df, 2018, 2018, grid=grid, log=lambda *a: None)


def test_update_keeps_first_year(tmp_path, monkeypatch):
    from src import update_data
    path = tmp_path / 'update_state.json'
    monkeypatch.setattr(update_data, 'STATE_PATH', str(path))
    assert update_data.stored_first_year() is None
    path.write_text(json.dumps({'updated': '2026-12-01T00:00:00', 'first_year': 2005}))
    assert update_data.stored_first_year() == 2005
