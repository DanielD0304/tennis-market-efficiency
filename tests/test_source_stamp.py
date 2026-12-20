"""Datenstand im Backtest und im Experiment-Log (#115), nur erfundene Zeilen."""
import hashlib
import os

import pandas as pd
import pytest

from src import data_loader, update_data
from src.evaluation import backtest, experiment
from tests.test_evaluation import synthetic_matches


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


def test_same_size_and_mtime(tmp_path, monkeypatch, capsys):
    path = tmp_path / 'matches.csv'
    monkeypatch.setattr(data_loader, 'MATCHES_PATH', path)
    df = synthetic_matches((2018, 2019), per_month=2)
    df.loc[0, 'tourney_name'] = 'Zwei\nZeilen'
    df.to_csv(path, index=False)
    before = path.stat()
    old = backtest.load_prepared('atp', 2019, None)
    stamp = old.attrs['daten']
    assert len(old) == 24 and f'n={len(df)} sha256={_digest(path)}' in stamp
    assert stamp in capsys.readouterr().out and str(tmp_path) not in stamp
    path.write_bytes(path.read_bytes().replace(b'Open 1', b'Open 2'))
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
    changed = data_loader.load_matches(path=path).attrs['daten']
    assert changed != stamp and changed.split('sha256=')[0] == stamp.split('sha256=')[0]
    args = ('atp', 2015, 2024, {})
    assert (experiment.table_cache_key(*args, data_stamp=stamp) !=
            experiment.table_cache_key(*args, data_stamp=changed))


def test_change_during_load(tmp_path):
    path = tmp_path / 'matches.csv'
    path.write_text('tourney_date\n20190101\n')
    before = path.stat()
    path.write_text('tourney_date\n20190101\n20190102\n')
    with pytest.raises(RuntimeError, match='während des Ladens'):
        data_loader.source_stamp(path, 1, before)


@pytest.mark.parametrize('cache', [True, False])
def test_runner_logs_all_inputs_after_refresh(tmp_path, monkeypatch, capsys, cache):
    path, early = tmp_path / 'matches.csv', tmp_path / 'matches_from2005.csv'
    monkeypatch.setattr(data_loader, 'MATCHES_PATH', path)
    monkeypatch.setattr(update_data, 'history_paths', lambda year: (early, None))
    synthetic_matches((2005,), per_month=1).to_csv(early, index=False)
    df = synthetic_matches((2015, 2021), per_month=1)
    monkeypatch.setattr(data_loader, 'refresh_matches', lambda hours: df.to_csv(path, index=False))
    log, doc = tmp_path / 'log.csv', tmp_path / 'EXP.md'
    doc.write_text('\n'.join(experiment.LOG_MARKERS), encoding='utf-8')
    pd.DataFrame([{'datum': '2026-01-01', 'basis': 'alt'}],
                 columns=[c for c in experiment.LOG_COLUMNS if c != 'daten']).to_csv(log, index=False)
    variant = 'gbdt.form:history=2005'

    def fake_run(matches, variants, *args, **kwargs):
        assert variants == [variant]
        if cache:
            assert kwargs['cache_key']['daten'] == matches.attrs['daten']
        else:
            assert kwargs['cache_key'] is None
        from tests.test_experiment import _table
        return None, _table(model=variant), None

    monkeypatch.setattr(experiment, 'run_tour_prepared', fake_run)
    experiment.main(['--variants', variant, '--base', 'gbdt:history=2005', '--issue', '115',
                     '--tour', 'atp', '--refresh', '--mask-scores', 'main=0.5',
                     '--log-path', str(log), '--doc-path', str(doc)] + ([] if cache else ['--no-cache']))
    rows = pd.read_csv(log, dtype=str, keep_default_na=False)
    assert len(rows) == 2 and rows.iloc[0]['daten'] == '' and rows.iloc[0]['basis'] == 'alt'
    stamp = rows.iloc[1]['daten']
    assert stamp in capsys.readouterr().out
    assert f'n=24 sha256={_digest(path)}' in stamp and f'n=12 sha256={_digest(early)}' in stamp
