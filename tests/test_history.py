"""
Längere Historie und Elo2-Sätze als Variante (src/history.py, #53). Nur erfundene Matches.

Wie bei den Feature-Gruppen (tests/test_features.py): Die Tabelle einer Variante mit eigenem Datenstand darf nur
Matches vor der Zeile sehen (Abschneiden, Ergebnis), der Live-Zustand (Elo2, FeatureBuilder) gibt dieselben Werte wie
die Tabelle, und die Basis bleibt bitgleich.
"""
import json
import os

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
    assert recipe_of('gbdt.known:gaps=nan') == Recipe(gaps='nan') and Recipe(2005, gaps='nan').tag == 'h2005_gaps-nan'


def test_recipe_validation():
    assert Recipe(history=2005).validate(2015) == Recipe(history=2005)
    with pytest.raises(ValueError, match='nach --data-start'):
        Recipe(history=2017).validate(2015)
    with pytest.raises(ValueError, match='unbekannter Elo2-Satz'):
        Recipe(elo2='gibtsnicht').validate(2015)
    assert Recipe(elo2='standard').elo2_params() is ELO2_PARAMS
    with pytest.raises(ValueError, match='gaps'):
        Recipe(gaps='raten').validate(2015)


def test_experiment_args_check_recipes():
    args = experiment.parse_args(['--variants', 'gbdt:history=2005', '--issue', '53'])
    assert args.recipes['atp'] == {'gbdt': Recipe(2005), 'gbdt:history=2005': Recipe(2005)}
    assert experiment.parse_args(['--variants', 'gbdt:seed=1', '--issue', '53']).recipes['wta'] == {
        'gbdt': Recipe(2005), 'gbdt:seed=1': Recipe(2005)}
    for bad in ('gbdt:history=2016', 'gbdt:history=None', 'gbdt:history=True', 'gbdt:elo2=gibtsnicht'):
        with pytest.raises(SystemExit):
            experiment.parse_args(['--variants', bad, '--issue', '53'])


def test_history_defaults_and_overrides_per_tour(monkeypatch):
    from src.feature_groups import DEFAULT_HISTORY

    monkeypatch.setitem(DEFAULT_HISTORY, 'wta', 2010)
    names = ['market', 'elo2', 'gbdt', 'gbdt.form', 'gbdt.plain', 'gbdt:history=2015', 'stack']
    plan = history.model_recipes(names, 'wta', 2015)
    assert plan == {'gbdt': Recipe(2010), 'gbdt.form': Recipe(2010), 'gbdt.plain': Recipe(2010),
                    'gbdt:history=2015': Recipe(2015)}
    assert history.model_recipes(['gbdt'], 'atp', 2000) == {'gbdt': Recipe(2000)}
    plan = history.model_recipes(names, 'atp', 2015, {'history': 2008})
    assert plan['gbdt'] == Recipe(2005) and plan['gbdt.form'] == Recipe(2008)
    assert plan['gbdt:history=2015'] == Recipe(2015)
    assert experiment.basis_label('wta', data_start=2009).endswith('Historie ab 2009')


def test_make_gbdt_keeps_recipe_out_of_lightgbm():
    base, var = make_predictors(['gbdt', 'gbdt:history=2005:seed=2'])[1:]
    assert base.recipe == Recipe() and var.recipe == Recipe(history=2005)
    assert 'history' not in var.params.extra and var.params.seed == 2
    # Ohne eigenen Datenstand läuft die Variante nicht still als Basis
    with pytest.raises(RuntimeError, match='eigenen Datenstand'):
        var.prepare(prepare_matches(synthetic_matches(years=(2019,), per_month=5)))


def test_recipe_variant_sits_on_tour_default():
    """Seit #47 ist 'gbdt' das Standardmodell der Tour: history=/elo2= ändern nur den Datenstand, nicht die Gruppen."""
    from src.feature_groups import default_groups
    base, var, plain = make_predictors(['gbdt', 'gbdt:history=2005', 'gbdt.plain:history=2005'], tour='wta')[1:]
    assert base.groups == var.groups == default_groups('wta') != ()
    assert plain.groups == () and plain.recipe == var.recipe == Recipe(history=2005)
    assert base.recipe == Recipe()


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


def test_gaps_keep_the_default_history():
    """gaps-Varianten (#42) laufen mit derselben Vorgeschichte wie gbdt, sonst misst der Vergleich beides zugleich."""
    from src.feature_groups import DEFAULT_HISTORY
    for tour, first in DEFAULT_HISTORY.items():
        assert history.model_recipes(['gbdt', 'gbdt.known:gaps=nan'], tour, 2015) == {
            'gbdt': Recipe(history=first), 'gbdt.known:gaps=nan': Recipe(history=first, gaps='nan')}


def test_gaps_share_matches_and_change_the_table(raw):
    """gaps= (#42): kein eigener Frame, nur eine eigene Tabelle."""
    holes = raw.assign(score=raw['score'].where(raw.index % 2 == 0, np.nan))
    plain, nan = Recipe(history=2017, gaps='half'), Recipe(history=2017, gaps='nan')
    sources = prepare_recipes(holes, [plain, nan, Recipe(gaps='typical')], 2018)
    assert sources[nan] is sources[plain] and sources[Recipe(gaps='typical')] is sources[Recipe()]
    preds = make_predictors(['gbdt:history=2017:gaps=half', 'gbdt.known:history=2017:gaps=nan'])[1:]  # ohne market
    tables = history.attach_sources(preds, sources)
    assert set(tables) == {plain, nan}
    old, new = (p.shared.get(sources[Recipe()]) for p in preds)
    assert old['game_share_a'].notna().sum() > new['game_share_a'].notna().sum()
    assert 'score_known_rate_a' in new and 'score_known_rate_a' not in old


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


def _two_files(raw, monkeypatch, tmp_path, split=2018, rename=None):
    """
    Gemeinsame Datei ab split und lange Historie als eigener build-Lauf über alle Jahre, in dem einzelne Spieler
    anders heißen (rename), wie es die globale Namensauflösung in sources/build.py bei mehr Jahren tun kann.
    """
    import src.data_loader as dl
    from src import update_data
    rename = rename or {}
    year = history.tourney_year(raw)
    main = raw[(year >= split).to_numpy()].reset_index(drop=True)
    long = raw.copy()
    for col in ('winner_name', 'loser_name'):
        long[col] = long[col].map(lambda n: rename.get(n, n))
    long_path = tmp_path / 'matches_from2017.csv'
    long_path.write_text('dummy')
    monkeypatch.setattr(update_data, 'FIRST_YEAR', split)
    monkeypatch.setattr(update_data, 'DATA_DIR', str(tmp_path))
    calls = []

    def fake_load(first_year=None, last_year=None, refresh=True, max_age_hours=24, tour=None, path=None):
        calls.append(path)
        df = long if path is not None else main
        assert path is None or path == str(long_path)
        y = history.tourney_year(df)
        keep = (y >= (first_year or 0)) & (y <= (last_year or 9999))
        return df[keep.to_numpy()].reset_index(drop=True)
    monkeypatch.setattr(dl, 'load_matches', fake_load)
    return main, long_path, calls


def test_long_history_keeps_shared_rows(raw, monkeypatch, tmp_path):
    """
    Review #53: Die lange Historie darf die Zeilen ab dem Stichtag nicht verändern. Ab FIRST_YEAR kommt alles aus der
    gemeinsamen Datei (bitgleich), davor aus der eigenen Datei mit Namen in der Schreibweise der gemeinsamen Datei.
    """
    main, _, calls = _two_files(raw, monkeypatch, tmp_path, rename={'Player 03': 'P. Drei', 'Player 07': 'Sieben X'})
    df = history.load_long(2017, 2019, 'atp', log=lambda *a: None)
    assert None in calls  # gemeinsame Datei wird gelesen, nicht nur die lange Historie
    year = history.tourney_year(df)
    shared = df[(year >= 2018).to_numpy()].reset_index(drop=True)
    pd.testing.assert_frame_equal(shared, main)
    early = df[(year < 2018).to_numpy()]
    assert len(early) == (history.tourney_year(raw) == 2017).sum()
    names = set(early['winner_name']) | set(early['loser_name'])
    assert 'P. Drei' not in names and 'Sieben X' not in names and {'Player 03', 'Player 07'} <= names
    # Die Basis eines Experiments mit history= ist dieselbe wie ohne
    out = history.load_recipes('atp', [Recipe(history=2017)], 2018, 2019, log=lambda *a: None)
    pd.testing.assert_frame_equal(out[Recipe()], prepare_matches(main, columns=MODEL_COLUMNS))


@pytest.mark.parametrize('tour', ['atp', 'wta'])
def test_cli_gbdt_matches_live_training(tour, monkeypatch, tmp_path):
    """CLI mit impliziter Vorgeschichte gegen Live-Fit am gleichen Stichtag, auf erfundenen Daten."""
    pytest.importorskip('lightgbm')
    from src.evaluation import backtest
    from src.feature_groups import DEFAULT_HISTORY, default_groups
    from src.models.gbdt import GBDTParams, train_live

    raw = synthetic_matches(years=(2017, 2018, 2019, 2020), per_month=20, n_players=16, seed=3)
    raw['tour'] = tour
    monkeypatch.setitem(DEFAULT_HISTORY, tour, 2017)
    _, long_path, calls = _two_files(raw, monkeypatch, tmp_path)
    params = GBDTParams(max_rounds=15, min_data_in_leaf=15, num_threads=1)
    actual = {}

    def small(*args, **kwargs):
        predictors = make_predictors(*args, **kwargs)
        for p in predictors:
            if hasattr(p, 'shared'):
                p.min_train, p.params = 300, params
        return predictors

    def capture(frame, names, predictors, **kwargs):
        actual.update({p.name: p for p in predictors})
        actual['pred'] = frame

    monkeypatch.setattr(backtest, 'make_predictors', small)
    monkeypatch.setattr(backtest, 'report', capture)
    monkeypatch.setattr(backtest, 'save', lambda *args: 'synthetisch')
    backtest.main(['--tour', tour, '--models', 'market,elo2,gbdt,stack', '--no-refresh', '--data-start', '2018',
                   '--start', '2020', '--end', '2020', '--warmup', '0', '--gbdt-refit', 'year'])
    assert calls == [None, str(long_path)]
    pred = actual['gbdt']
    assert pred.recipe == Recipe(2017) and pred.groups == default_groups(tour)
    assert pred.table['date'].dt.year.min() == 2017
    assert len(pred.fits) == 1
    train = raw[raw.tourney_date < '20200101']
    live = train_live(prepare_matches(train, columns=MODEL_COLUMNS), params=params, train_from=2018, history=2017)
    n = ((train.tourney_date >= '20180101') & train.status.ne('W/O')).sum()
    assert pred.fits[0]['n'] == n
    table = gbdt_table(prepare_matches(raw, columns=MODEL_COLUMNS), groups=live.groups).set_index('match_id')
    rows = table.loc[actual['pred'].match_id]
    np.testing.assert_allclose(actual['pred'].p_gbdt, live.predict(rows), rtol=0, atol=1e-12)
    assert actual['pred'].p_stack.notna().all()


def test_runner_attaches_correct_history_per_model(raw, monkeypatch, tmp_path):
    from src.feature_groups import DEFAULT_HISTORY

    monkeypatch.setitem(DEFAULT_HISTORY, 'atp', 2017)
    _two_files(raw.assign(tour='atp'), monkeypatch, tmp_path)
    seen = []

    def check(matches, predictors, *args, **kw):
        market, base, extra, short = predictors
        assert base.shared is extra.shared and base.shared is not short.shared
        assert base.shared.source.year.min() == 2017
        assert short.shared.source.year.min() == matches.year.min() == 2018
        seen.append(True)
        raise StopIteration

    monkeypatch.setattr(experiment, 'walk_forward', check)
    monkeypatch.setitem(experiment.WINDOWS, 'dev', (2019, 2019))
    with pytest.raises(StopIteration):
        experiment.main(['--tour', 'atp', '--data-start', '2018', '--variants', 'gbdt.form,gbdt:history=2018',
                         '--issue', '123', '--no-cache', '--no-log'])
    assert seen


def test_name_map_needs_clear_majority(raw):
    year = history.tourney_year(raw)
    base = raw[(year >= 2018).to_numpy()].reset_index(drop=True)
    long = base.copy()
    long['winner_name'] = long['winner_name'].replace({'Player 01': 'Kurz P.'})
    long['loser_name'] = long['loser_name'].replace({'Player 01': 'Kurz P.'})
    assert history.name_map(long, base) == {'Kurz P.': 'Player 01'}
    # Steht eine Kurzform für zwei Spieler (wie 'Martin A.'), bleibt sie, wie sie ist
    long['winner_name'] = long['winner_name'].replace({'Player 02': 'Kurz P.'})
    long['loser_name'] = long['loser_name'].replace({'Player 02': 'Kurz P.'})
    assert 'Kurz P.' not in history.name_map(long, base)
    assert history.name_map(base, base) == {}


def test_load_recipes_needs_early_data(raw, monkeypatch, tmp_path):
    _, long_path, _ = _two_files(raw, monkeypatch, tmp_path)
    long_path.unlink()
    with pytest.raises(ValueError, match='update_data --first-year 2017'):
        history.load_recipes('atp', [Recipe(history=2017)], 2018, 2019, log=lambda *a: None)
    long_path.write_text('dummy')
    out = history.load_recipes('atp', [Recipe(history=2017)], 2018, 2019, log=lambda *a: None)
    assert set(out) == {Recipe(), Recipe(history=2017)}
    assert out[Recipe(history=2017)]['year'].min() == 2017 and out[Recipe()]['year'].min() == 2018
    # Ohne lange Historie fehlen die Jahre in der gemeinsamen Datei: Abbruch statt still die Basis messen
    with pytest.raises(ValueError, match='update_data --first-year 2016'):
        history.load_recipes('atp', [Recipe(history=2016)], 2018, 2019, log=lambda *a: None)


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


def test_update_writes_long_history_to_own_file(tmp_path, monkeypatch):
    """
    Review #53: build() löst Namen über alle geladenen Zeilen auf; mehr Jahre in data/matches.csv würden deren Zeilen
    ab FIRST_YEAR verändern (Training, Live-Pfad, BASELINE.md). Ein Lauf mit --first-year vor FIRST_YEAR schreibt
    deshalb in eigene Dateien, und der Standardlauf liest kein gemerktes Jahr aus einem früheren Lauf.
    """
    from src import update_data as ud
    main, state = tmp_path / 'matches.csv', tmp_path / 'update_state.json'
    monkeypatch.setattr(ud, 'DATA_DIR', str(tmp_path))
    monkeypatch.setattr(ud, 'MATCHES_PATH', str(main))
    monkeypatch.setattr(ud, 'STATE_PATH', str(state))
    assert ud.history_paths(ud.FIRST_YEAR) == (str(main), str(state))
    years_seen = []
    row = {'tour': 'atp', 'level': 'main', 'source': 'sackmann', 'tourney_date': '20150105', 'match_date': '20150105',
           'winner_name': 'A B', 'loser_name': 'C D'}
    monkeypatch.setattr(ud.sackmann, 'download', lambda years, **k: years_seen.append(min(years)))
    monkeypatch.setattr(ud.sackmann, 'load', lambda years, **k: [dict(row)])
    monkeypatch.setattr(ud.sackmann, 'load_players', lambda tour: {})
    monkeypatch.setattr(ud.tml, 'download', lambda *a, **k: None)
    monkeypatch.setattr(ud.tml, 'load', lambda *a, **k: [])
    monkeypatch.setattr(ud.tuk, 'download', lambda *a, **k: None)
    monkeypatch.setattr(ud.tuk, 'load', lambda *a, **k: [])
    monkeypatch.setattr(ud.tuk, 'missing', lambda *a, **k: [])
    monkeypatch.setattr(ud.espn, 'download', lambda *a, **k: [])
    monkeypatch.setattr(ud.espn, 'load', lambda *a, **k: [])
    monkeypatch.setattr(ud.markets, 'load', lambda *a, **k: [])
    stats = dict(sackmann=1, tml=0, tuk=0, espn=0, duplicates=0, with_odds=0)
    monkeypatch.setattr(ud.build_mod, 'build', lambda sack, *a, **k: (list(sack), dict(stats)))
    quiet = dict(log=lambda *a: None, tours=('atp',), levels=('main',))

    ud.update(first_year=2005, **quiet)
    assert not main.exists() and not state.exists()
    long_matches, long_state = ud.history_paths(2005)
    assert long_matches == str(tmp_path / 'matches_from2005.csv') and os.path.exists(long_matches)
    assert json.loads(open(long_state, encoding='utf-8').read())['first_year'] == 2005

    ud.update(**quiet)  # Standardlauf danach: wieder ab FIRST_YEAR in die gemeinsame Datei
    assert years_seen == [2005, ud.FIRST_YEAR]
    assert main.exists() and json.loads(state.read_text(encoding='utf-8'))['first_year'] == ud.FIRST_YEAR
