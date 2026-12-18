"""
Tests für die Hyperparameter-Suche (#52): Suchraum und Variantennamen, Level-Gewichte, Monotonie, verschachtelte
Fenster und Rangliste. Erfundene Daten.
"""
import numpy as np
import pandas as pd
import pytest

from src.evaluation import backtest, experiment, search
from src.evaluation.predictors import make_predictors, playable, prepare_matches
from src.models import tuning
from tests.test_evaluation import synthetic_matches


# ------------------------------------------------------------------ Suchraum

def test_sample_configs_fixed_distinct_and_parseable():
    from src.models.gbdt import GBDTParams, make_gbdt

    names = tuning.search_variants()
    assert len(names) == tuning.MAX_CONFIGS == 40
    assert len(set(names)) == 40 and names == tuning.search_variants()  # fest über den Seed
    assert 'gbdt' not in names and all(n.startswith('gbdt:') for n in names)
    assert all(',' not in n for n in names)  # --variants trennt mit Komma
    for name in names:
        p = make_gbdt(name, refit='year')
        values = {**{k: getattr(p.params, k) for k in ('num_leaves', 'min_data_in_leaf', 'feature_fraction',
                                                       'lambda_l2', 'learning_rate')},
                  'lambda_l1': p.params.extra.get('lambda_l1', 0), 'path_smooth': p.params.extra.get('path_smooth', 0),
                  'val_months': p.val_months}
        assert all(values[k] in tuning.SPACE[k] for k in tuning.SPACE), name
        assert values != tuning.DEFAULT
        assert set(p.params.extra) <= {'lambda_l1', 'path_smooth'}
    assert {k: getattr(GBDTParams(), k) for k in ('num_leaves', 'min_data_in_leaf', 'feature_fraction', 'lambda_l2',
                                                    'learning_rate')} == {k: tuning.DEFAULT[k] for k in (
        'num_leaves', 'min_data_in_leaf', 'feature_fraction', 'lambda_l2', 'learning_rate')}
    with pytest.raises(ValueError, match='höchstens'):
        tuning.sample_configs(41)
    assert tuning.search_variants(3, prefix='gbdt.serve')[0].startswith('gbdt.serve:')


def test_variant_name_order():
    assert tuning.variant_name({'lambda_l1': 0.1, 'num_leaves': 31}) == 'gbdt:num_leaves=31:lambda_l1=0.1'
    assert tuning.variant_name({'feature_fraction': 1.0}) == 'gbdt:feature_fraction=1'


def test_tuning_variants_sit_on_standard_model():
    """Seit #47 ist 'gbdt' das Standardmodell der Tour (serve + elox): #52-Varianten und Suchnamen erben dessen Gruppen,
    'gbdt.plain:...' rechnet ohne Gruppen wie vor #47."""
    from src.feature_groups import default_groups
    from src.models.gbdt import make_gbdt

    for tour in ('atp', 'wta'):
        base = make_gbdt('gbdt', tour=tour).groups
        assert base == default_groups(tour) and base
        for name in tuning.LEVEL_VARIANTS + tuning.MONOTONE_VARIANTS + tuning.search_variants(3):
            assert make_gbdt(name, tour=tour).groups == base, name
        assert make_gbdt('gbdt.plain:main_weight=2', tour=tour).groups == ()
    assert tuning.search_variants(3, prefix='gbdt.form')[0].startswith('gbdt.form:')


# ------------------------------------------------------------------ Monotonie und Level-Gewichte

def test_monotone_vector():
    feats = ['elo_diff', 'elo_a', 'elo2_mix_diff', 'elo2_prob_a']
    assert tuning.monotone_vector(feats, 1) == [1, 0, 1, 0]
    assert tuning.monotone_vector(feats, True) == [1, 0, 1, 0]
    assert tuning.monotone_vector(feats, 'elo2_mix_diff+elo2_prob_a') == [0, 0, 1, 1]
    with pytest.raises(ValueError, match='fehlen'):
        tuning.monotone_vector(feats, 'nope_diff')
    with pytest.raises(ValueError, match='spiegelsymmetrisch'):
        tuning.monotone_vector(feats, 'elo_a')


def test_level_weights():
    m = pd.DataFrame({'match_id': [1, 2, 3, 3, 4], 'level': ['main', 'challenger', 'itf', 'itf', None]})
    idx = pd.Index([4, 3, 2, 1, 9])
    assert tuning.level_weights(m, idx, {'main': 1, 'challenger': 1}) is None
    w = tuning.level_weights(m, idx, {'main': 4, 'challenger': 2})
    np.testing.assert_array_equal(w, [4, 1, 2, 4, 4])  # ohne Level -> main wie in prepare_matches
    with pytest.raises(ValueError):
        tuning.level_weights(m, idx, {'main': 0})


@pytest.fixture(scope='module')
def leveled():
    pytest.importorskip('lightgbm')
    m = prepare_matches(synthetic_matches(years=(2018, 2019, 2020), per_month=40, n_players=30))
    rng = np.random.default_rng(1)
    m['level'] = rng.choice(['main', 'challenger', 'itf'], size=len(m), p=[0.3, 0.3, 0.4])
    return m


def _shrink(preds):
    for p in preds:
        if hasattr(p, 'shared'):
            p.min_train, p.params.max_rounds = 500, 60
    return preds


def test_ones_as_weights_change_nothing(leveled):
    """Gewichte alle 1 geben dieselben Bäume wie ohne Gewichte: der Standardpfad bleibt bitgleich."""
    from src.models.gbdt import GBDTParams, fit_on_history, gbdt_table

    table = gbdt_table(leveled)
    rows = table[playable(leveled).to_numpy() & (table['date'] < '2020-01-01').to_numpy()]
    params = GBDTParams(max_rounds=60)
    y, d = rows['label'].to_numpy(float), rows['date']
    plain = fit_on_history(rows, y, d, params)
    ones = fit_on_history(rows, y, d, params, weights=np.ones(len(rows)))
    heavy = fit_on_history(rows, y, d, params, weights=np.where(np.arange(len(rows)) % 2, 4.0, 1.0))
    np.testing.assert_allclose(plain.predict(rows), ones.predict(rows), rtol=0, atol=1e-12)
    assert not np.allclose(plain.predict(rows), heavy.predict(rows))


def test_level_weight_variant_in_walk_forward(leveled):
    preds = _shrink(make_predictors(['gbdt', 'gbdt:main_weight=4', 'gbdt:monotone=1'], gbdt_refit='year'))
    out = backtest.walk_forward(leveled, preds, 2020, 2020, log=lambda *a: None)
    base, weighted, mono = [p for p in preds if hasattr(p, 'shared')]
    assert base._w is None and 'monotone_constraints' not in base.params.extra
    assert weighted._w is not None and set(np.unique(weighted._w)) == {1.0, 4.0}
    lv = leveled.drop_duplicates('match_id').set_index('match_id')['level'].reindex(weighted.table.index)
    assert (weighted._w[(lv == 'main').to_numpy()] == 4).all() and (weighted._w[(lv != 'main').to_numpy()] == 1).all()
    assert not np.allclose(out['p_gbdt'], out['p_gbdt:main_weight=4'])
    assert out['p_gbdt:main_weight=4'].notna().mean() > 0.95
    assert mono.model.booster.params.get('monotone_constraints') is not None or \
        'monotone_constraints' in mono.model.booster.model_to_string()


def test_monotone_prediction_rises_with_rating_gap(leveled):
    """Mit Monotonie steigt p(A) in elo2_mix_diff und elo_diff, wenn sonst alles gleich bleibt (auch symmetrisiert)."""
    from src.models.gbdt import FEATURES, GBDTParams, fit_on_history, gbdt_table

    table = gbdt_table(leveled)
    rows = table[playable(leveled).to_numpy()]
    params = GBDTParams(max_rounds=80, min_data_in_leaf=20,
                        extra={'monotone_constraints': tuning.monotone_vector(FEATURES, 1)})
    model = fit_on_history(rows, rows['label'].to_numpy(float), rows['date'], params)
    X = rows[FEATURES].to_numpy(float)[:50]
    for col in tuning.MONOTONE_DEFAULT:
        j = FEATURES.index(col)
        grid = np.linspace(-400, 400, 9)
        ps = []
        for g in grid:
            Xg = X.copy()
            Xg[:, j] = g
            ps.append(model.predict_raw(Xg))
        assert (np.diff(np.array(ps), axis=0) >= -1e-12).all(), col


# ------------------------------------------------------------------ Fenster und Suche

def test_nested_windows():
    assert experiment.SELECT == (2021, 2022) and experiment.VERIFY == (2023, 2024)
    assert experiment.SELECT[0] == experiment.DEV[0] and experiment.VERIFY[1] == experiment.DEV[1]
    assert experiment.VERIFY[1] < experiment.HOLDOUT[0]
    args = experiment.parse_args(['--variants', 'gbdt:num_leaves=31', '--issue', '52', '--window', 'verify'])
    assert experiment.WINDOWS[args.window] == experiment.VERIFY


def test_parts_cover_all():
    names = tuning.search_variants()
    parts = [search.part_of(names, (k, 3)) for k in (1, 2, 3)]
    assert sum(parts, []) == names and [len(p) for p in parts] == [14, 13, 13]
    assert search.parse_part('') == (1, 1) and search.parse_part('2/4') == (2, 4)
    with pytest.raises(ValueError):
        search.parse_part('5/4')
    args = search.parse_args(['--part', '2/4', '--prefix', 'gbdt'])
    assert args.part_k_n == (2, 4) and len(args.variant_list) == 40


def test_search_needs_explicit_prefix(monkeypatch, capsys):
    """#52: Die Wahl läuft erst nach #47/#48 auf dem angenommenen Modell; ohne --prefix bricht sie vor dem Laden ab."""
    def no_data(*a, **k):
        raise AssertionError("Daten dürfen ohne --prefix nicht geladen werden")

    monkeypatch.setattr(search, 'load_prepared', no_data)
    for argv in (['--tour', 'atp', '--part', '1/4'], []):
        with pytest.raises(SystemExit):
            search.main(argv)
        assert '#47' in capsys.readouterr().err
    assert search.parse_args(['--list']).prefix == 'gbdt'
    assert search.parse_args(['--rank']).prefix == 'gbdt'
    args = search.parse_args(['--prefix', 'gbdt.form'])
    assert all(v.startswith('gbdt.form:') for v in args.variant_list)


def test_rank_and_spread():
    rows = []
    for tour in ('atp', 'wta'):
        for i in range(7):
            rows.append({'tour': tour, 'variante': f'gbdt:num_leaves={i}', 'fenster': '2021–2022', 'refit': 'year',
                         'dll_main': -0.0001 * i, 'ki_low': -0.0001 * i - 0.0003, 'ki_high': -0.0001 * i + 0.0003})
    rows.append({**rows[0], 'dll_main': -0.01, 'ki_low': -0.011, 'ki_high': -0.009})  # wiederholter Teil gilt
    top = search.rank(pd.DataFrame(rows))
    atp = top[top['tour'] == 'atp']
    assert len(atp) == 5 and list(atp['rang']) == [1, 2, 3, 4, 5]
    assert atp.iloc[0]['variante'] == 'gbdt:num_leaves=0' and bool(atp.iloc[0]['ueber_rauschen'])
    assert atp.iloc[1]['variante'] == 'gbdt:num_leaves=6' and bool(atp.iloc[1]['ueber_rauschen'])
    assert not bool(atp.iloc[4]['ueber_rauschen'])  # -0.0003, KI mit 0
    sp = search.spread(top)
    assert sp.loc['wta', 'spannweite'] == pytest.approx(0.0004)
    cmd = search.confirm_command(top, 'atp')
    assert '--window verify' in cmd and '--issue 52' in cmd and 'gbdt:num_leaves=0,' in cmd


def test_result_rows_and_csv(tmp_path):
    table = pd.DataFrame([{'scope': s, 'model': 'gbdt:num_leaves=31', 'n': 10, 'mean_diff': d, 'ci_low': d - 1e-3,
                           'ci_high': d + 1e-3, 'quarters_better': '5/8'}
                          for s, d in (('alle', -0.001), ('main', -0.002), ('challenger', 0.0), ('itf', 0.001))])
    rows = search.result_rows(table, ['gbdt:num_leaves=31'], 'atp', experiment.SELECT, 'year')
    path = tmp_path / 'search.csv'
    search.append_results(rows, path)
    search.append_results(rows, path)
    back = pd.read_csv(path)
    assert list(back.columns) == search.RESULT_COLUMNS and len(back) == 2
    assert back.loc[0, 'dll_main'] == pytest.approx(-0.002) and back.loc[0, 'quartale'] == '5/8'
    assert np.isnan(back.loc[0, 'dll_main_scharf'])
