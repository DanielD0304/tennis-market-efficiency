"""Rauschgrenze (#84): Seeds teilen eine Tabelle, ein abgebrochener Lauf macht weiter, die Streuung stimmt."""
import numpy as np
import pandas as pd
import pytest

from src.evaluation import noise
from src.evaluation.backtest import walk_forward
from src.evaluation.predictors import make_predictors, prepare_matches
from src.models import gbdt
from tests.test_evaluation import synthetic_matches

quiet = lambda *a: None  # noqa: E731


@pytest.fixture(scope='module')
def matches():
    df = prepare_matches(synthetic_matches(years=(2018, 2019, 2020), per_month=100))
    df.attrs['daten'] = 'matches.csv n=3600'
    return df


@pytest.fixture
def loaded(matches, monkeypatch):
    monkeypatch.setattr(noise, 'load', lambda *a: (matches, None))
    return matches


def test_seed_runs_equal_the_backtest_and_build_one_table(matches, monkeypatch):
    built = []
    build = gbdt.SharedTable._build
    monkeypatch.setattr(gbdt.SharedTable, '_build', lambda self, m: built.append(1) or build(self, m))
    runs = dict(noise.seed_runs(matches, [0, 3], 2020, 2020, log=quiet))
    assert len(built) == 1
    models = make_predictors(['market', 'gbdt', 'gbdt:seed=3'], gbdt_refit='year', tour='atp')
    want = walk_forward(matches, models, 2020, 2020, log=quiet)
    np.testing.assert_array_equal(runs[0]['p_gbdt:seed=0'], want['p_gbdt'])
    np.testing.assert_array_equal(runs[3]['p_gbdt:seed=3'], want['p_gbdt:seed=3'])
    assert not np.array_equal(want['p_gbdt'], want['p_gbdt:seed=3'])


def test_run_resumes_and_refuses_another_state(loaded, tmp_path, monkeypatch):
    path, calls = str(tmp_path / 'n.parquet'), []
    real = noise.seed_runs
    monkeypatch.setattr(noise, 'seed_runs', lambda m, seeds, *a: calls.append(list(seeds)) or real(m, seeds, *a))
    first = noise.run('atp', 2, 2020, 2020, path=path, log=quiet)
    both = noise.run('atp', 3, 2020, 2020, path=path, log=quiet)
    assert calls == [[0, 1], [2]]
    pd.testing.assert_series_equal(first['p_seed1'], both['p_seed1'])
    assert noise.run('atp', 3, 2020, 2020, path=path, log=quiet) is not None and len(calls) == 2
    assert list(noise.noise_table(pd.read_parquet(path))['seeds']) == [3, 3, 3]
    loaded.attrs['daten'], old = 'matches.csv n=9', loaded.attrs['daten']
    with pytest.raises(SystemExit, match='anderen Stand'):
        noise.run('atp', 4, 2020, 2020, path=path, log=quiet)
    loaded.attrs['daten'] = old


def test_spread():
    s = noise.spread([0.600, 0.601, 0.603])
    assert s['sd'] == pytest.approx(0.0015275, abs=1e-7) and s['spannweite'] == pytest.approx(0.003)
    # Chi-Quadrat mit 2 Freiheitsgraden: 0,52- bis 6,28-fach
    assert s['sd_low'] / s['sd'] == pytest.approx(0.5207, abs=1e-4)
    assert s['sd_high'] / s['sd'] == pytest.approx(6.2847, abs=1e-3)
    assert s['paare95'] == pytest.approx(0.0029) and s['diff95'] == pytest.approx(1.96 * 2 ** 0.5 * s['sd'])


def test_table_selects_matches():
    p = pd.DataFrame({'level': ['main', 'main', 'main', 'itf', 'main'], 'status': ['completed'] * 4 + ['W/O'],
                      'market_source': ['ps', 'b365', 'ps', None, 'ps'], 'p_market': [.5, .5, np.nan, np.nan, .5],
                      'label': [1, 0, 1, 1, 0], 'p_seed0': .6, 'p_seed1': .5, 'p_seed2': .7})
    assert noise.noise_table(p).set_index('auswahl')['n'].to_dict() == {'Haupttour': 3, 'Haupttour scharf': 1,
                                                                        'alle Level': 4}


def test_cli_protects_the_holdout(capsys):
    for bad in (['--end', '2027'], ['--seeds', '2'], ['--out', 'x.parquet']):
        with pytest.raises(SystemExit):
            noise.main(bad)
    assert '--confirm' in capsys.readouterr().err
