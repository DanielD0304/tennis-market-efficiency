"""
Speicher des Walk-forward (#80): Die sparsamen Pfade (Spalten-Arrays statt to_dict('records'), vorab angelegte
Feature-Matrix, schlanke prepare_matches, keine Kopie in walk_forward, Trainingsmatrix über Zeilenpositionen) liefern
dieselben Vorhersagen wie vorher.

tests/fixtures/gbdt_reference.csv hält p_gbdt und p_stack des Codes vor #80 (Commit a3998f8) auf den erfundenen
Matches aus test_evaluation.synthetic_matches. Toleranz: mit DTYPE float64 (Standard) gleich bis auf 1e-12, die
Feature-Tabelle exakt. float32 ist nur eine Option: Werte bis auf 3e-8 gleich, die Bäume aber nicht (siehe gbdt.DTYPE).
"""
import os

import time

import numpy as np
import pandas as pd
import pytest

from src.evaluation import backtest
from src.evaluation.predictors import MODEL_COLUMNS, make_predictors, prepare_matches
from src.features import FEATURE_COLUMNS, FeatureBuilder, KEY_COLUMNS, feature_table
from tests.test_evaluation import synthetic_matches

REFERENCE = os.path.join(os.path.dirname(__file__), 'fixtures', 'gbdt_reference.csv')
# Gleich bis auf Rundung: float64 rechnet dieselben Operationen in derselben Reihenfolge wie vorher
PRED_ATOL = 1e-12


def _raw():
    raw = synthetic_matches(years=(2017, 2018, 2019, 2020), per_month=40, n_players=30)
    # Spalten, die kein Modell liest und die schlanke prepare_matches weglässt
    return raw.assign(w_ace=3.0, l_ace=1.0, location='Somewhere')


def _old_feature_table(matches):
    """feature_table wie vor #80: to_dict('records') über alle Spalten, Zeilen als Dicts, DataFrame daraus."""
    builder, rows = FeatureBuilder(), []
    for m in matches.to_dict('records'):
        rows.append(builder.row(m))
        builder.update(m)
    return pd.DataFrame(rows, columns=KEY_COLUMNS + FEATURE_COLUMNS)


def _tol():
    from src.models.gbdt import DTYPE
    return 0.0 if DTYPE == np.float64 else 3e-8


@pytest.fixture(scope="module")
def raw():
    return _raw()


@pytest.fixture(scope="module")
def full(raw):
    return prepare_matches(raw)


@pytest.fixture(scope="module")
def slim(raw):
    return prepare_matches(raw, columns=MODEL_COLUMNS)


def test_feature_table_same_as_records_version(full):
    old, new = _old_feature_table(full), feature_table(full)
    assert list(new.columns) == list(old.columns)
    for c in KEY_COLUMNS:
        assert new[c].tolist() == old[c].tolist(), c
    assert all(new[c].dtype == np.float64 for c in FEATURE_COLUMNS)  # wie vor #80, float32 verschiebt die Bins
    np.testing.assert_array_equal(new[FEATURE_COLUMNS].to_numpy(float), old[FEATURE_COLUMNS].to_numpy(float))


def test_gbdt_table_same_as_before(full):
    """gbdt_table schreibt alles in ein Array; Werte wie feature_table + add_elo2 vor #80."""
    from src.models.gbdt import DTYPE, FEATURES, add_elo2, gbdt_table
    old = add_elo2(_old_feature_table(full), full)
    new = gbdt_table(full)
    assert (new.index == full.index).all()
    assert all(new[c].dtype == DTYPE for c in FEATURES)
    np.testing.assert_allclose(new[FEATURES].to_numpy(float), old[FEATURES].to_numpy(float), rtol=_tol(),
                               atol=_tol())
    # Ein float-Block für alle Features: GBDTPredictor nimmt ihn ohne Kopie
    X = new[FEATURES].to_numpy(DTYPE)
    assert np.shares_memory(X, new[FEATURES[0]].to_numpy())


def test_prepare_matches_slim_keeps_values(full, slim):
    assert len(slim) == len(full)
    assert slim['match_id'].tolist() == full['match_id'].tolist()
    assert {'location', 'winner_elo_after', 'PSW', 'winner_elo2'}.isdisjoint(slim.columns)
    assert {'w_ace', 'l_ace'} <= set(slim.columns)  # Aufschlag-Stats braucht die Gruppe serve (#47)
    for c in slim.columns:
        pd.testing.assert_series_equal(slim[c], full[c], check_names=True)
    # Alles, was Features und Backtest-Ausgabe lesen, ist noch da
    from src.features import INPUT_COLUMNS
    assert {c for c in INPUT_COLUMNS + backtest.PREDICTION_COLUMNS if c in full.columns} <= set(slim.columns)


def test_walk_forward_leaves_matches_alone(slim):
    before = slim.copy()
    preds = make_predictors(['market', 'rank', 'elo', 'elo2', 'blend'])
    backtest.walk_forward(slim, preds, 2019, 2020, log=lambda *a: None)
    pd.testing.assert_frame_equal(slim, before)


def test_gbdt_predictions_same_as_before_80(slim):
    """Walk-forward wie im gbdt_run-Test (test_models.py), Vorhersagen gegen die des Codes vor #80."""
    pytest.importorskip('lightgbm')
    preds = make_predictors(['market', 'elo2', 'gbdt', 'stack'], gbdt_refit='year')
    gbdt = next(p for p in preds if p.name == 'gbdt')
    gbdt.min_train = 500
    gbdt.params.max_rounds = 200
    out = backtest.walk_forward(slim, preds, 2020, 2020, log=lambda *a: None, warmup=1)
    ref = pd.read_csv(REFERENCE).set_index('match_id')
    got = out.set_index('match_id').loc[ref.index]
    for c in ('p_gbdt', 'p_stack'):
        np.testing.assert_allclose(got[c].to_numpy(float), ref[c].to_numpy(float), rtol=0, atol=PRED_ATOL)


def test_fit_on_history_rows_same_as_frame(full):
    """Trainingsmatrix über Zeilenpositionen (GBDTPredictor) gibt dasselbe Modell wie die DataFrame-Auswahl."""
    pytest.importorskip('lightgbm')
    from src.models.gbdt import DTYPE, FEATURES, GBDTParams, fit_on_history, gbdt_table
    table = gbdt_table(full)
    hist = table[(table['year'] < 2020) & (table['status'] != 'W/O')]
    params = GBDTParams(max_rounds=60, min_data_in_leaf=20)
    a = fit_on_history(hist, hist['label'].to_numpy(float), hist['date'], params)
    rows = np.flatnonzero(table.index.isin(hist.index))
    X = table[FEATURES].to_numpy(DTYPE)
    b = fit_on_history(X, table['label'].to_numpy(float)[rows], table['date'].iloc[rows], params, rows=rows)
    test = table[table['year'] == 2020]
    assert a.best_iteration == b.best_iteration
    np.testing.assert_array_equal(a.predict(test), b.predict(test))


def test_swap_into_same_as_swap(full):
    from src.models.gbdt import DTYPE, FEATURES, gbdt_table, swap, swap_into, swap_plan
    X = gbdt_table(full)[FEATURES]
    got = swap_into(X.to_numpy(DTYPE), np.empty((len(X), len(FEATURES)), DTYPE), swap_plan(FEATURES))
    np.testing.assert_array_equal(got, swap(X).to_numpy(DTYPE))


def test_memprofile_meter_measures_step():
    pytest.importorskip('psutil')
    from src.evaluation.memprofile import MB, Meter, process_peak
    meter = Meter(log=lambda *a: None)
    with meter.step('Array'):
        a = np.ones(20_000_000)  # 160 MB
        a.sum()
        time.sleep(0.2)  # länger als das Abtastintervall (20 ms), sonst verpasst der Sampler das Array auf schnellen Rechnern
        del a
    table = meter.table()
    row = table.iloc[0]
    assert row['schritt'] == 'Array' and row['cpu_s'] >= 0
    assert row['peak_mb'] - row['vorher_mb'] > 100
    assert table.iloc[-1]['schritt'] == 'Prozess gesamt' and table.iloc[-1]['peak_mb'] >= row['peak_mb']
    # Der Wert des Betriebssystems selbst muss das Array auch gesehen haben, bis auf dessen Zählungenauigkeit
    assert process_peak(meter.proc.memory_info()) / MB > row['peak_mb'] - 16


@pytest.mark.parametrize('system_peak', [None, 1, 10 ** 15])
def test_memprofile_process_peak_is_never_below_a_step(monkeypatch, system_peak):
    """Meldet das System weniger als abgetastet (Raspberry Pi 5: 447 statt 449 MB) oder nichts, zählt die Abtastung."""
    pytest.importorskip('psutil')
    from src.evaluation import memprofile
    monkeypatch.setattr(memprofile, 'process_peak', lambda info: system_peak)
    meter = memprofile.Meter(log=lambda *a: None)
    with meter.step('leer'):
        pass
    step, total = meter.table()['peak_mb']
    assert total == max((system_peak or 0) / memprofile.MB, step)


def test_float32_option_stays_symmetric(full, monkeypatch):
    """DTYPE float32 (spart Speicher, ändert die Bäume): Tabelle bis auf Rundung gleich, Vorhersage exakt symmetrisch."""
    pytest.importorskip('lightgbm')
    from src.models import gbdt
    ref = gbdt.gbdt_table(full)
    monkeypatch.setattr(gbdt, 'DTYPE', np.float32)
    table = gbdt.gbdt_table(full)
    assert all(table[c].dtype == np.float32 for c in gbdt.FEATURES)
    np.testing.assert_allclose(table[gbdt.FEATURES].to_numpy(float), ref[gbdt.FEATURES].to_numpy(float),
                               rtol=1e-6, atol=3e-8)
    hist = table[table['status'] != 'W/O']
    model = gbdt.fit_on_history(hist, hist['label'].to_numpy(float), hist['date'],
                                gbdt.GBDTParams(max_rounds=60, min_data_in_leaf=20))
    np.testing.assert_allclose(model.predict(gbdt.swap(table)), 1 - model.predict(table), atol=1e-9)


class _Stop(Exception):
    pass


def _watch_raw(monkeypatch, module):
    """
    load_matches liefert erfundene Rohdaten und merkt sich je Aufruf einen weakref auf den Rohframe. walk_forward
    prüft, dass zu Beginn des Walk-forward kein Rohframe mehr lebt (#80, Review: CLI und Runner hielten ihn fest),
    und bricht dann ab.
    """
    import gc
    import weakref

    import src.data_loader as data_loader

    calls, alive = [], []

    def fake_load(first_year=None, last_year=None, refresh=True, max_age_hours=24, tour=None):
        df = _raw()
        df['tour'] = tour
        calls.append({'tour': tour, 'refresh': refresh, 'ref': weakref.ref(df)})
        return df

    def fake_walk(matches, predictors, start, end, **kw):
        gc.collect()
        alive.extend(c['tour'] for c in calls if c['ref']() is not None)
        assert len(matches) > 0 and set(matches['tour']) == {calls[-1]['tour']}
        raise _Stop

    monkeypatch.setattr(data_loader, 'load_matches', fake_load)
    monkeypatch.setattr(module, 'walk_forward', fake_walk)
    return calls, alive


def test_backtest_main_frees_raw_frame(monkeypatch):
    calls, alive = _watch_raw(monkeypatch, backtest)
    with pytest.raises(_Stop):
        backtest.main(['--tour', 'all', '--start', '2019', '--end', '2020', '--data-start', '2017',
                       '--models', 'market,elo'])
    assert [c['tour'] for c in calls] == ['atp']  # je Tour geladen, nicht beide auf einmal
    assert calls[0]['refresh'] is True
    assert alive == []


def test_experiment_main_frees_raw_frame(monkeypatch, tmp_path):
    from src.evaluation import experiment
    from src.feature_groups import DEFAULT_HISTORY

    monkeypatch.setitem(DEFAULT_HISTORY, 'wta', 2017)  # Beginn der erfundenen Daten

    calls, alive = _watch_raw(monkeypatch, experiment)
    with pytest.raises(_Stop):
        experiment.main(['--variants', 'gbdt:seed=1', '--issue', '80', '--tour', 'wta', '--data-start', '2017',
                         '--mask-scores', 'main=0.5', '--no-cache', '--no-log',
                         '--log-path', str(tmp_path / 'log.csv'), '--doc-path', str(tmp_path / 'doc.md')])
    assert [c['tour'] for c in calls] == ['wta']
    assert calls[0]['refresh'] is False
    assert alive == []


@pytest.mark.parametrize('cluster', ['none', 'player_week'])
def test_experiment_main_passes_cluster_to_compare(monkeypatch, tmp_path, cluster):
    """--cluster kommt über load_recipes und run_tour_prepared bei compare_to_base an (Merge von #80 und #85)."""
    from src.evaluation import experiment
    from src.feature_groups import DEFAULT_HISTORY
    import src.data_loader as data_loader

    monkeypatch.setitem(DEFAULT_HISTORY, 'wta', 2017)

    seen = []

    def fake_load(first_year=None, last_year=None, refresh=True, max_age_hours=24, tour=None):
        df = _raw()
        df['tour'] = tour
        return df

    def fake_compare(predictions, models, **kw):
        seen.append(kw.get('cluster'))
        raise _Stop

    monkeypatch.setattr(data_loader, 'load_matches', fake_load)
    monkeypatch.setattr(experiment, 'walk_forward', lambda *a, **kw: pd.DataFrame())
    monkeypatch.setattr(experiment.metrics, 'compare_to_base', fake_compare)
    with pytest.raises(_Stop):
        experiment.main(['--variants', 'gbdt:seed=1', '--issue', '80', '--tour', 'wta', '--data-start', '2017',
                         '--cluster', cluster, '--no-cache', '--no-log',
                         '--log-path', str(tmp_path / 'log.csv'), '--doc-path', str(tmp_path / 'doc.md')])
    assert seen == [cluster]


@pytest.mark.parametrize('seed', [0, 3])
def test_training_matrices_give_the_same_trees_as_one_array(seed):
    """_augment als Liste gegen ein einziges gespiegeltes Array, über der Stichprobe von LightGBM (200.000 Zeilen)."""
    import lightgbm as lgb
    from src.models.gbdt import DTYPE, FEATURES, GBDTModel, GBDTParams, swap
    rng = np.random.default_rng(seed)
    cols = [c for c in FEATURES if c.startswith(('elo2', 'h2h'))]
    X = rng.normal(size=(110_000, len(cols))).round(3).astype(DTYPE)
    X[rng.random(X.shape) < 0.1] = np.nan
    X[rng.random(X.shape) < 0.1] = 0
    y = (np.nan_to_num(X[:, 0]) + rng.normal(size=len(X)) > 0).astype(float)
    parts, labels = GBDTModel(features=cols)._augment([X[:70_001], X[70_001:]], y)
    whole = np.concatenate([X, swap(pd.DataFrame(X, columns=cols)).to_numpy()])
    np.testing.assert_array_equal(np.concatenate(parts), whole)
    assert parts[0].base is X  # das Original wird nicht kopiert
    params = {**GBDTParams(seed=seed).lgb(), 'num_threads': 2}
    a, b = (lgb.train(params, lgb.Dataset(d, labels), num_boost_round=20).model_to_string() for d in (whole, parts))
    assert a == b
