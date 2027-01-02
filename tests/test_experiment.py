"""
Tests für den Experiment-Runner (#37): Varianten-Namen, Annahmeregel, Holdout-Sperre, Log und Doku-Tabelle,
Score-Maske, Cache der Feature-Tabelle und unverändertes Standard-gbdt. Synthetische Daten.
"""
import os

import numpy as np
import pandas as pd
import pytest

from src import feature_groups
from src.evaluation import backtest, experiment, metrics, timing
from src.evaluation.predictors import make_predictors, playable, prepare_matches
from tests.test_evaluation import synthetic_matches


def _table(main=(-0.002, -0.003, -0.001, '12/16'), challenger=(0.0, -0.001, 0.001), itf=(0.0, -0.001, 0.001),
           model='gbdt:seed=1'):
    rows = []
    for scope, vals in (('alle', main), ('main', main), ('challenger', challenger), ('itf', itf)):
        diff, lo, hi = vals[:3]
        rows.append({'scope': scope, 'model': model, 'n': 1000, 'mean_diff': diff, 'ci_low': lo, 'ci_high': hi,
                     'quarters_better': vals[3] if len(vals) > 3 else '8/16'})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ Varianten-Namen

def test_parse_variant_and_params():
    from src.models.gbdt import GBDTParams, make_params, parse_variant, split_overrides

    assert parse_variant('gbdt') == ((), {})
    assert parse_variant('elo2') is None
    assert parse_variant('gbdt:seed=1:num_leaves=31:objective=xentropy') == (
        (), {'seed': 1, 'num_leaves': 31, 'objective': 'xentropy'})
    assert parse_variant('gbdt.form.serve:num_leaves=31') == (('serve', 'form'), {'num_leaves': 31})
    with pytest.raises(ValueError, match='Feature-Gruppe'):
        parse_variant('gbdt.nope')
    with pytest.raises(ValueError):
        parse_variant('gbdt:seed')

    params, extra, pred = split_overrides({'seed': 2, 'max_bin': 63, 'seeds': 3, 'half_life': 2.5})
    assert params == {'seed': 2} and extra == {'max_bin': 63}
    assert pred == {'n_seeds': 3, 'half_life_years': 2.5}
    p = make_params({'seed': 2, 'max_bin': 63})
    assert p.seed == 2 and p.extra == {'max_bin': 63} and p.lgb()['max_bin'] == 63
    assert make_params() == GBDTParams()


def test_make_predictors_variants():
    preds = make_predictors(['gbdt', 'gbdt:seed=1:seeds=2', 'gbdt:num_leaves=7'], gbdt_overrides={'seed': 5,
                                                                                                  'max_bin': 31})
    base, seed1, leaves = [p for p in preds if p.name.startswith('gbdt')]
    assert base.params.seed == 0 and base.params.extra == {}  # --params gilt nie für die Basis
    assert seed1.params.seed == 1 and seed1.n_seeds == 2 and seed1.params.extra == {'max_bin': 31}
    assert leaves.params.seed == 5 and leaves.params.num_leaves == 7
    assert base.shared is seed1.shared is leaves.shared
    with pytest.raises(ValueError):
        make_predictors(['gbdt.nope'])


def test_default_groups_per_tour():
    """Standard-gbdt je Tour mit DEFAULT_GROUPS, Gruppen im Namen kommen dazu, 'plain' lässt die Standardgruppen weg."""
    from src.feature_groups import DEFAULT_GROUPS, group_columns, live_groups
    from src.models.gbdt import FEATURES, parse_variant, variant_groups

    assert DEFAULT_GROUPS == {'atp': ('activity', 'context', 'speed'), 'wta': ('serve', 'elox', 'activity')}
    assert live_groups() == ('serve', 'elox', 'activity', 'context', 'speed')
    assert variant_groups('gbdt', 'atp') == ('activity', 'context', 'speed')
    assert variant_groups('gbdt', 'wta') == ('serve', 'elox', 'activity')
    assert variant_groups('gbdt.form:seed=1', 'wta') == ('serve', 'form', 'elox', 'activity')
    assert variant_groups('gbdt.elox', 'wta') == variant_groups('gbdt', 'wta')
    assert variant_groups('gbdt.elox', 'atp') == ('elox', 'activity', 'context', 'speed')
    assert variant_groups('gbdt.plain', 'wta') == ()
    assert variant_groups('gbdt.plain.serve', 'atp') == ('serve',)
    assert variant_groups('gbdt', None) == ()  # ohne Tour keine Standardgruppen
    assert parse_variant('gbdt.plain.serve:seed=1') == (('serve',), {'seed': 1})
    with pytest.raises(ValueError):
        variant_groups('gbdt', 'itf')

    preds = make_predictors(['gbdt', 'gbdt.form', 'gbdt.plain'], tour='wta')
    base, form, plain = [p for p in preds if p.name.startswith('gbdt')]
    assert base.features == FEATURES + group_columns(('serve', 'elox', 'activity'))
    assert form.groups == ('serve', 'form', 'elox', 'activity') and plain.features == FEATURES
    # Eine Tabelle für alle mit allen Gruppen; die Gruppen stehen im Cache-Schlüssel (SharedTable.get)
    assert base.shared is plain.shared and base.shared.groups == ('serve', 'form', 'elox', 'activity')


def test_tour_of():
    from src.evaluation.predictors import tour_of

    assert tour_of(pd.DataFrame({'tour': ['wta', 'wta']})) == 'wta'
    assert tour_of(pd.DataFrame({'x': [1]})) is None
    with pytest.raises(ValueError, match='mehreren Touren'):
        tour_of(pd.DataFrame({'tour': ['atp', 'wta']}))


def test_backtest_gbdt_uses_tour_groups(small_matches, monkeypatch):
    """run_prepared nimmt die Tour aus den Matches: 'gbdt' ist dort das Standardmodell mit den Gruppen der Tour."""
    from src.feature_groups import default_groups, group_columns
    from src.models.gbdt import FEATURES

    monkeypatch.setattr(backtest, 'walk_forward', lambda *a, **k: None)  # nur die Modelle, kein Lauf
    _, names, preds = backtest.run_prepared(small_matches, ['gbdt', 'gbdt.plain'], 2020, 2020,
                                            log=lambda *a: None, with_predictors=True)
    gbdt = {p.name: p for p in preds}
    tour = small_matches['tour'].iloc[0]
    assert gbdt['gbdt'].features == FEATURES + group_columns(default_groups(tour))
    assert gbdt['gbdt.plain'].features == FEATURES


# ------------------------------------------------------------------ Annahmeregel

def test_decide_accepts_clear_improvement():
    decision, failed = experiment.decide(_table(), 'gbdt:seed=1')
    assert failed == [] and decision.startswith('angenommen')
    assert 'Punkt 5' in decision  # live-Verfügbarkeit prüft niemand automatisch


@pytest.mark.parametrize('kwargs, rule', [
    ({'main': (-0.002, -0.004, 0.0001, '12/16')}, '1'),     # KI schließt 0 ein
    ({'main': (0.001, 0.0005, 0.002, '12/16')}, '1'),       # schlechter
    ({'main': (-0.002, -0.003, -0.001, '10/16')}, '2'),     # 10/16 < 2/3
    ({'itf': (0.002, 0.001, 0.003)}, '3'),                  # ITF signifikant schlechter
    ({'challenger': (0.002, 0.0005, 0.003)}, '3'),
    ({'main': (-0.0003, -0.0005, -0.0001, '12/16')}, '4'),  # unter der Rauschgrenze
    ({'main': (-0.00062, -0.0011, -0.0001, '12/16')}, '4'),  # über der alten Grenze 0,0005, unter 0,0007 (#84)
])
def test_decide_rejects(kwargs, rule):
    decision, failed = experiment.decide(_table(**kwargs), 'gbdt:seed=1')
    assert decision == 'verworfen'
    assert any(f.startswith(rule) for f in failed), failed


def test_decide_rule_boundaries_and_prerun():
    # genau zwei Drittel reichen, ein insignifikant schlechteres Level stört nicht
    decision, _ = experiment.decide(_table(main=(-0.002, -0.003, -0.001, '8/12'), itf=(0.001, -0.0005, 0.002)),
                                    'gbdt:seed=1')
    assert decision.startswith('angenommen')
    # knapp über der Rauschgrenze reicht (#84)
    assert experiment.decide(_table(main=(-0.00083, -0.0015, -0.0002, '14/16')), 'gbdt:seed=1')[1] == []
    # ohne Quartals-Refit nur ein Vorlauf
    assert experiment.decide(_table(), 'gbdt:seed=1', refit='year')[0].startswith('Vorlauf: angenommen')
    assert experiment.decide(_table(main=(0.001, 0, 0.002)), 'gbdt:seed=1', refit='year')[0] == 'Vorlauf: verworfen'


# ------------------------------------------------------------------ Kommandozeile

def test_holdout_needs_confirm(capsys):
    with pytest.raises(SystemExit):
        experiment.parse_args(['--variants', 'gbdt:seed=1', '--issue', '37', '--window', 'holdout'])
    assert '--confirm' in capsys.readouterr().err
    args = experiment.parse_args(['--variants', 'gbdt:seed=1', '--issue', '37', '--window', 'holdout', '--confirm'])
    assert experiment.WINDOWS[args.window] == experiment.HOLDOUT
    assert experiment.WINDOWS['dev'] == experiment.DEV == (2021, 2024)
    assert experiment.HOLDOUT[0] == 2027   # 2025–2026 ist seit #86 verbraucht


@pytest.mark.parametrize('module', [backtest, timing])
def test_backtest_and_timing_do_not_reach_the_holdout_by_accident(module, monkeypatch, capsys):
    """Ohne --confirm endet jede Auswertung vor 2027, noch bevor Daten geladen werden (#86)."""
    class Loaded(Exception):
        pass

    def load(*args, **kwargs):
        raise Loaded
    monkeypatch.setattr('src.data_loader.load_matches', load)
    monkeypatch.setattr('src.history.load_recipes', load)
    monkeypatch.setattr(backtest, 'load_prepared', load)
    with pytest.raises(SystemExit):
        module.main(['--end', '2027', '--no-refresh'])
    assert '--confirm' in capsys.readouterr().err
    for allowed in (['--end', '2026'], ['--end', '2027', '--confirm']):
        with pytest.raises(Loaded):
            module.main(allowed + ['--no-refresh'])


def test_args_validation():
    args = experiment.parse_args(['--variants', 'gbdt,gbdt:seed=1', '--issue', '37', '--params', 'max_bin=63',
                                  '--mask-scores', 'itf,challenger=0.35'])
    assert args.overrides == {'max_bin': 63} and args.mask == {'itf': 1.0, 'challenger': 0.35}
    for bad in (['--variants', 'gbdt'], ['--variants', 'elo2'], ['--variants', 'gbdt:seed=1', '--params', 'x'],
                ['--variants', 'gbdt:seed=1', '--mask-scores', 'itf=2']):
        with pytest.raises(SystemExit):
            experiment.parse_args(bad + ['--issue', '37'])


# ------------------------------------------------------------------ Log und Doku

def test_log_and_doc_table(tmp_path):
    log, doc = tmp_path / 'log.csv', tmp_path / 'EXP.md'
    start, end = experiment.LOG_MARKERS
    doc.write_text(f"# Kopf\n\n{start}\nalt\n{end}\n\nFuß\n", encoding='utf-8')
    table = _table(main=(0.0004, -0.0002, 0.001, '7/16'))
    table.loc[len(table)] = {'scope': 'main, scharfer Preis', 'model': 'gbdt:seed=1', 'n': 400, 'mean_diff': 0.0007,
                             'ci_low': -0.001, 'ci_high': 0.002, 'quarters_better': '6/16'}
    decisions = {'gbdt:seed=1': experiment.decide(table, 'gbdt:seed=1')}
    meta = {'datum': '2026-12-11', 'commit': 'abc1234', 'issue': 37, 'tour': 'atp', 'fenster': 'dev 2021–2024',
            'refit': 'quarter', 'cpu_s': 5400, 'uhr_s': 1800, 'notiz': ''}
    rows = experiment.log_rows(table, ['gbdt:seed=1'], decisions, meta)
    experiment.append_log(rows, log)
    experiment.append_log(rows, log)  # Kopfzeile nur einmal
    csv = pd.read_csv(log)
    assert list(csv.columns) == experiment.LOG_COLUMNS and len(csv) == 2
    assert csv.loc[0, 'entscheidung'] == 'verworfen' and csv.loc[0, 'n_scharf'] == 400
    assert csv.loc[0, 'dll_main'] == pytest.approx(0.0004)

    experiment.update_doc(log, doc)
    text = doc.read_text(encoding='utf-8')
    assert text.startswith('# Kopf') and text.rstrip().endswith('Fuß') and 'alt' not in text
    line = [l for l in text.splitlines() if 'abc1234' in l][0]
    assert '11.12.2026' in line and '`gbdt:seed=1`' in line and '+0,0004' in line and '[−0,0002, +0,0010]' in line
    assert 'verworfen (1:' in line and '90 min' in line
    experiment.update_doc(log, doc)  # wiederholbar
    assert doc.read_text(encoding='utf-8').count('abc1234') == 2


def test_repo_doc_has_markers():
    text = open(experiment.DOC_PATH, encoding='utf-8').read()
    assert all(m in text for m in experiment.LOG_MARKERS)


# ------------------------------------------------------------------ Score-Maske

def test_mask_scores():
    raw = synthetic_matches(years=(2020, 2021), per_month=20, n_players=20)
    raw['level'] = np.where(np.arange(len(raw)) % 2, 'itf', 'challenger')
    raw['minutes'] = 90.0
    assert experiment.mask_scores(raw, {}, 2021) is raw
    out = experiment.mask_scores(raw, {'itf': 1.0, 'challenger': 0.5}, 2021)
    year = raw['tourney_date'].str[:4].astype(int)
    played = raw['score'] != 'W/O'
    itf, ch = (raw['level'] == 'itf') & played, (raw['level'] == 'challenger') & played
    assert out.loc[itf & (year == 2021), 'score'].isna().all()
    assert out.loc[itf & (year == 2021), 'minutes'].isna().all()
    assert out.loc[year == 2020, 'score'].notna().all()        # Historie bleibt
    assert (out.loc[raw['score'] == 'W/O', 'score'] == 'W/O').all()
    share = out.loc[ch & (year == 2021), 'score'].isna().mean()
    assert 0.3 < share < 0.7
    again = experiment.mask_scores(raw, {'itf': 1.0, 'challenger': 0.5}, 2021)
    assert again['score'].isna().equals(out['score'].isna())   # gleiche Matches in jedem Lauf
    assert raw['score'].notna().all()                          # Eingabe unverändert


def test_mask_quali_and_start_year():
    """'quali' trifft genau die Qualifikation (#42), start_year legt die Lücke auch in die Trainingsjahre."""
    raw = synthetic_matches(years=(2020, 2021), per_month=20, n_players=20)
    i = np.arange(len(raw))
    raw['level'] = np.array(['main', 'challenger', 'itf'])[i % 3]
    raw['round'] = np.array(['Q1', 'QF', 'Q3', 'R32', ''])[i % 5]
    year, played = raw['tourney_date'].str[:4].astype(int), raw['score'] != 'W/O'
    mask = experiment.parse_mask('itf,main=quali')
    assert mask == {'itf': 1.0, 'main': 'quali'} and experiment.mask_text(mask) == 'itf=1,main=quali'
    wanted = played & ((raw['level'] == 'itf') | (raw['level'].eq('main') & raw['round'].isin(['Q1', 'Q3'])))
    out = experiment.mask_scores(raw, mask, 2021)
    assert out['score'].isna().equals(wanted & (year == 2021)) and (wanted & (year == 2021)).sum() > 20
    assert experiment.mask_scores(raw, mask, 2020)['score'].isna().equals(wanted)


def test_mask_from_args():
    args = experiment.parse_args(['--variants', 'gbdt:gaps=nan', '--issue', '42', '--mask-scores', 'itf,challenger=quali',
                                  '--mask-from', '2015'])
    assert args.mask_from == 2015 and args.mask == {'itf': 1.0, 'challenger': 'quali'}
    base = ['--variants', 'gbdt:gaps=nan', '--issue', '42']
    for bad in (['--mask-from', '2015'], ['--mask-scores', 'itf', '--mask-from', '2022'], ['--mask-scores', 'itf=halb']):
        with pytest.raises(SystemExit):
            experiment.parse_args(base + bad)
    assert experiment.parse_args(base + ['--mask-scores', 'itf', '--mask-from', '2021']).mask_from == 2021
    path = os.path.abspath(__file__)
    plain = experiment.table_cache_key('atp', 2015, 2024, {'itf': 1.0}, matches_path=path)
    assert 'mask_from' not in plain
    assert experiment.table_cache_key('atp', 2015, 2024, {'itf': 1.0}, matches_path=path, mask_from=2015) != plain


@pytest.mark.parametrize('start', [None, 2018])
def test_main_mask_from_and_save(monkeypatch, tmp_path, start):
    """--mask-from und --save durch den ganzen Runner: Lücke ab dem richtigen Jahr, Cache-Schlüssel, Datei, Notiz."""
    from src import data_loader
    from src.feature_groups import DEFAULT_HISTORY
    monkeypatch.setitem(DEFAULT_HISTORY, 'wta', 2018)
    monkeypatch.setitem(experiment.WINDOWS, 'dev', (2020, 2020))
    monkeypatch.setattr(data_loader, 'load_matches',
                        lambda **k: synthetic_matches((2018, 2019, 2020), per_month=5).assign(tour='wta', level='itf'))
    monkeypatch.setattr(data_loader, 'MATCHES_PATH', __file__)
    seen, variant = {}, 'gbdt:gaps=nan'

    def fake_run(matches, variants, *a, **k):
        seen.update(k)
        return pd.DataFrame({'match_id': ['m'], 'p_gbdt': [0.5]}), _table(model=variant), None

    monkeypatch.setattr(experiment, 'run_tour_prepared', fake_run)
    log, doc = tmp_path / 'log.csv', tmp_path / 'doc.md'
    doc.write_text('\n'.join(experiment.LOG_MARKERS), encoding='utf-8')
    experiment.main(['--tour', 'wta', '--data-start', '2018', '--variants', variant, '--issue', '42', '--mask-scores',
                     'itf', '--save', str(tmp_path / 'pred'), '--log-path', str(log), '--doc-path', str(doc)]
                    + (['--mask-from', str(start)] if start else []))
    for m in seen['sources'].values():
        gap = m[m['status'] != 'W/O'].groupby('year')['score'].apply(lambda s: s.isna().all())
        assert gap.to_dict() == {2018: bool(start), 2019: bool(start), 2020: True}
    assert seen['cache_key'].get('mask_from') == start
    assert pd.read_parquet(tmp_path / 'pred' / 'wta.parquet')['match_id'].tolist() == ['m']
    assert ('Masken ab 2018' in pd.read_csv(log)['notiz'][0]) == bool(start)


def test_compare_runs(tmp_path):
    """Zwei Läufe auf denselben Matches (#42): Zahlen wie compare_to_base in einem Lauf, andere Matches fallen auf."""
    from src.evaluation import compare_runs

    rng, n = np.random.default_rng(0), 1500
    day = pd.Timestamp('2021-01-01') + pd.to_timedelta(np.arange(n) // 2, unit='D')
    f = pd.DataFrame({'match_id': np.arange(n).astype(str), 'date': day, 'year': day.year, 'tour': 'atp',
                      'tourney_name': rng.choice(list('ABC'), n), 'level': rng.choice(['main', 'itf'], n),
                      'label': rng.integers(0, 2, n), 'status': rng.choice(['completed', 'W/O'], n, p=[.95, .05]),
                      'market_source': rng.choice(['ps', 'avg'], n), 'p_market': rng.uniform(.2, .8, n),
                      'p_x': rng.uniform(.2, .8, n), 'p_y': rng.uniform(.2, .8, n)})
    f.loc[::17, 'p_x'] = np.nan
    f.loc[::13, 'p_y'] = np.nan
    want = pd.concat([metrics.compare_to_base(g, ['x', 'y'], base='x', n_boot=50).assign(jahr=j)
                      for j, g in [('alle', f), *((str(y), g) for y, g in f.groupby('year'))]], ignore_index=True)
    want = want.rename(columns={'ll_x': 'll_voll'}).assign(model='neu')
    a, b = tmp_path / 'a.parquet', tmp_path / 'b.parquet'
    f.drop(columns='p_y').to_parquet(a)
    f.drop(columns=['p_x', 'p_y']).assign(**{'p_gbdt': .5, 'p_gbdt:gaps=nan': f['p_y']}).to_parquet(b)
    compare_runs.main([f"voll={a}:x", f"neu={b}:gbdt:gaps=nan", '--years', '--bootstrap', '50', '--csv',
                       str(tmp_path / 't.csv')])
    got = pd.read_csv(tmp_path / 't.csv', keep_default_na=False, na_values=[''])
    want.to_csv(tmp_path / 'w.csv', index=False)
    want = pd.read_csv(tmp_path / 'w.csv', keep_default_na=False, na_values=[''])
    assert 'main, scharfer Preis' in set(got['scope'])
    pd.testing.assert_frame_equal(got, want[got.columns])

    for other in (f.assign(label=1 - f['label']), f.assign(match_id=f['match_id'].to_numpy()[::-1]), f.iloc[1:]):
        with pytest.raises(ValueError, match='andere Matches'):
            compare_runs.join_runs([('a', f, 'x'), ('b', other, 'y')])
    for bad in ([f"voll={a}:x"], [f"market={a}:x", f"neu={b}:gbdt"], [f"voll={a}:x", f"voll={b}:gbdt"]):
        with pytest.raises(SystemExit):
            compare_runs.main(bad)


def test_mask_stats():
    """Stat-Maske (#47, Punkt 5): Stats der Level ab Fensterbeginn weg, gleiche Matches wie die Score-Maske."""
    from src.feature_groups import STAT_COLUMNS
    raw = synthetic_matches(years=(2020, 2021), per_month=20, n_players=20)
    raw['level'] = np.where(np.arange(len(raw)) % 2, 'itf', 'challenger')
    for c in STAT_COLUMNS:
        raw[c] = '7'  # aus der CSV kommen die Stats teils als Text
    assert experiment.mask_stats(raw, {}, 2021) is raw
    out = experiment.mask_stats(raw, {'itf': 1.0, 'challenger': 0.5}, 2021)
    year = raw['tourney_date'].str[:4].astype(int)
    played = raw['score'] != 'W/O'
    itf, ch = (raw['level'] == 'itf') & played, (raw['level'] == 'challenger') & played
    assert out.loc[itf & (year == 2021), STAT_COLUMNS].isna().all().all()
    assert (out.loc[year == 2020, STAT_COLUMNS] == 7.0).all().all()   # Historie bleibt
    assert out['score'].equals(raw['score'])                          # Scores bleiben
    scores = experiment.mask_scores(raw, {'itf': 1.0, 'challenger': 0.5}, 2021)
    assert out['w_ace'].isna().equals(scores['score'].isna() & played)  # dieselben Matches wie die Score-Maske
    assert 0.3 < out.loc[ch & (year == 2021), 'w_ace'].isna().mean() < 0.7
    both = experiment.apply_masks(raw, {'itf': 1.0}, {'itf': 1.0}, 2021)
    assert both.loc[itf & (year == 2021), 'score'].isna().all() and both.loc[itf & (year == 2021), 'w_ace'].isna().all()
    assert (raw[STAT_COLUMNS] == '7').all().all()                     # Eingabe unverändert


def test_stat_mask_args_and_cache_key():
    args = experiment.parse_args(['--variants', 'gbdt.plain', '--issue', '47', '--mask-stats', 'itf,challenger=0.37'])
    assert args.stat_mask == {'itf': 1.0, 'challenger': 0.37} and args.mask == {}
    with pytest.raises(SystemExit):
        experiment.parse_args(['--variants', 'gbdt.plain', '--issue', '47', '--mask-stats', 'itf=0'])
    path = os.path.abspath(__file__)
    plain = experiment.table_cache_key('atp', 2015, 2024, {}, matches_path=path)
    assert 'stat_mask' not in plain                                   # alte Cache-Schlüssel bleiben gültig
    assert experiment.table_cache_key('atp', 2015, 2024, {}, matches_path=path, stat_mask={}) == plain
    masked = experiment.table_cache_key('atp', 2015, 2024, {}, matches_path=path, stat_mask={'itf': 1.0})
    assert masked != plain and masked['stat_mask'] == [('itf', 1.0)]


def test_log_basis_column(tmp_path, monkeypatch):
    """Die Log-Zeile sagt, was 'gbdt' war (#47): ältere Logs bekommen 'gbdt ohne Gruppen', neue die Standardgruppen."""
    assert experiment.LOG_COLUMNS[-1] == 'basis'
    assert experiment.basis_label('atp') == 'gbdt + activity + context + speed, Historie ab 2005, gaps=typical'
    assert experiment.basis_label('wta') == 'gbdt + serve + elox + activity, Historie ab 2005'
    assert experiment.basis_label(None) == experiment.BASIS_PLAIN
    monkeypatch.setitem(feature_groups.DEFAULT_GAPS, 'atp', 'half')
    before = experiment.basis_label('atp')
    monkeypatch.setitem(feature_groups.DEFAULT_GAPS, 'atp', 'typical')
    assert experiment.basis_label('atp') == before + ', gaps=typical'
    assert experiment.basis_label('atp', 'gbdt:gaps=half') == before + ' (gaps=half)'
    log, doc = tmp_path / 'log.csv', tmp_path / 'EXP.md'
    old_cols = experiment.LOG_COLUMNS[:-2]
    log.write_text(','.join(old_cols) + '\n' + ','.join(['2026-12-18', 'abc', '47', 'atp', 'gbdt.serve']
                                                       + [''] * (len(old_cols) - 5)) + '\n', encoding='utf-8')
    experiment.append_log([{'datum': '2026-12-19', 'commit': 'def', 'issue': 47, 'tour': 'atp',
                            'variante': 'gbdt.form', 'basis': experiment.basis_label('wta')}], log)
    csv = pd.read_csv(log, dtype=str, keep_default_na=False)
    assert list(csv.columns) == experiment.LOG_COLUMNS and len(csv) == 2
    assert list(csv['basis']) == ['gbdt ohne Gruppen', 'gbdt + serve + elox + activity, Historie ab 2005']
    start, end = experiment.LOG_MARKERS
    doc.write_text(f"{start}\n{end}\n", encoding='utf-8')
    experiment.update_doc(log, doc)
    text = doc.read_text(encoding='utf-8')
    assert 'Basis gbdt ohne Gruppen' in text and 'Basis gbdt + serve + elox + activity' in text


def test_repo_log_has_basis():
    """Alle Zeilen im Repo-Log nennen ihre Basis; bis zur Übernahme (#47) ist es gbdt ohne Gruppen."""
    log = pd.read_csv(experiment.LOG_PATH, dtype=str, keep_default_na=False)
    assert list(log.columns) == experiment.LOG_COLUMNS
    assert (log['basis'] != '').all()


# ------------------------------------------------------------------ gbdt im Lauf

@pytest.fixture(scope='module')
def small_matches():
    pytest.importorskip('lightgbm')
    return prepare_matches(synthetic_matches(years=(2018, 2019, 2020), per_month=40, n_players=30))


def _shrink(preds):
    for p in preds:
        if hasattr(p, 'shared'):
            p.min_train, p.params.max_rounds = 500, 60
    return preds


def test_default_gbdt_unchanged(small_matches):
    """Standard-gbdt über make_predictors liefert dieselben Vorhersagen wie der direkte Fit wie vor #37."""
    from src.models.gbdt import FEATURES, fit_on_history, gbdt_table

    preds = _shrink(make_predictors(['gbdt', 'gbdt:seed=3'], gbdt_refit='year'))
    out = backtest.walk_forward(small_matches, preds, 2020, 2020, log=lambda *a: None)
    base = next(p for p in preds if p.name == 'gbdt')
    assert base.features == FEATURES and base.model.features == FEATURES

    table = gbdt_table(small_matches).set_index('match_id')
    table = table[~table.index.duplicated()]
    hist = small_matches[(small_matches['date'] < '2020-01-01') & playable(small_matches)]
    rows = table.loc[hist['match_id']]
    ref = fit_on_history(rows, rows['label'].to_numpy(float), rows['date'], base.params)
    expected = ref.predict(table.loc[out['match_id']])
    np.testing.assert_allclose(out['p_gbdt'].to_numpy(), expected, rtol=0, atol=1e-12)
    assert not np.allclose(out['p_gbdt'], out['p_gbdt:seed=3'])


def test_run_tour_cache_and_probe(small_matches, tmp_path, monkeypatch):
    """Probelauf (Variante = anderer Seed) gibt eine Entscheidung, der zweite Lauf baut die Tabelle nicht neu."""
    import src.models.gbdt as gbdt

    raw = synthetic_matches(years=(2018, 2019, 2020), per_month=40, n_players=30)
    built = []
    original = gbdt.gbdt_table
    monkeypatch.setattr(gbdt, 'gbdt_table', lambda *a, **k: built.append(1) or original(*a, **k))
    monkeypatch.setattr(experiment, 'make_predictors', lambda *a, **k: _shrink(make_predictors(*a, **k)))
    stamp = tmp_path / 'matches.csv'
    stamp.write_text('x')
    key = {'matches': str(stamp), 'code': 'test'}
    monkeypatch.setattr(gbdt.SharedTable, '__init__', _with_root(gbdt.SharedTable.__init__, tmp_path))

    for _ in range(2):
        preds, table, _ = experiment.run_tour(raw, ['gbdt:seed=1'], (2020, 2020), refit='year', cache_key=key,
                                              n_boot=100, log=lambda *a: None)
    assert len(built) == 1
    assert {'alle', 'main'} <= set(table['scope'])
    decision, failed = experiment.decide(table, 'gbdt:seed=1', refit='year')
    assert decision == 'Vorlauf: verworfen' and failed  # ein anderer Seed ist keine Verbesserung
    assert preds['p_gbdt:seed=1'].notna().mean() > 0.95


def test_run_tour_other_base(tmp_path, monkeypatch):
    """--base: Die Varianten werden gegen ein anderes Modell gemessen, 'gbdt' darf dann selbst Variante sein."""
    import src.models.gbdt as gbdt

    raw = synthetic_matches(years=(2018, 2019, 2020), per_month=40, n_players=30)
    monkeypatch.setattr(experiment, 'make_predictors', lambda *a, **k: _shrink(make_predictors(*a, **k)))
    monkeypatch.setattr(gbdt.SharedTable, '__init__', _with_root(gbdt.SharedTable.__init__, tmp_path))
    preds, table, _ = experiment.run_tour(raw, ['gbdt', 'gbdt.plain'], (2020, 2020), refit='year', n_boot=50,
                                          log=lambda *a: None, base='gbdt.plain')
    assert set(table['model']) == {'gbdt'}
    assert 'll_gbdt.plain' in table.columns
    assert preds['p_gbdt.plain'].notna().mean() > 0.95


def test_parse_args_base():
    args = experiment.parse_args(['--variants', 'gbdt,gbdt.plain.elox', '--issue', '47', '--base', 'gbdt.plain'])
    assert args.base == 'gbdt.plain' and args.variant_list == ['gbdt', 'gbdt.plain.elox']
    assert experiment.basis_label('atp', 'gbdt.plain') == experiment.BASIS_PLAIN + ', Historie ab 2005, gaps=typical'
    assert experiment.basis_label('atp', 'gbdt.plain.elox') == 'gbdt + elox, Historie ab 2005, gaps=typical'
    assert experiment.basis_label('atp', 'gbdt.plain:history=2015:num_leaves=31') == (
        f"{experiment.BASIS_PLAIN}, Historie ab 2015, gaps=typical (num_leaves=31)")
    with pytest.raises(SystemExit):
        experiment.parse_args(['--variants', 'gbdt.plain', '--issue', '47', '--base', 'gbdt.plain'])
    with pytest.raises(SystemExit):
        experiment.parse_args(['--variants', 'gbdt', '--issue', '47', '--base', 'gbdt.plain', '--params', 'max_bin=63'])


def _with_root(init, root):
    def wrapped(self, *a, **k):
        k.setdefault('cache_root', str(root))
        init(self, *a, **k)
    return wrapped


def test_compare_to_base_columns(small_matches):
    preds = _shrink(make_predictors(['gbdt', 'gbdt:seed=2'], gbdt_refit='year'))
    out = backtest.walk_forward(small_matches, preds, 2020, 2020, log=lambda *a: None)
    table = metrics.compare_to_base(out, ['gbdt', 'gbdt:seed=2'], n_boot=100)
    row = table[table['scope'] == 'alle'].iloc[0]
    assert row['mean_diff'] == pytest.approx(row['ll_model'] - row['ll_gbdt'])
    assert row['ci_low'] <= row['mean_diff'] <= row['ci_high']
    assert row['quarters_better'].endswith('/4')
    assert 'main, scharfer Preis' in set(table['scope'])


def test_table_code_covers_feature_modules():
    """Jede Moduldatei, die die Feature-Bausteine auf Modulebene importieren, gehört in den Cache-Schlüssel (#48).
    Sonst lädt ein Experiment nach einer Code-Änderung dort still eine alte Feature-Tabelle."""
    import ast
    import os

    from src import cache

    src_dir = cache.SRC_DIR
    covered = {os.path.normpath(name) for name in experiment.TABLE_CODE}
    missing = set()
    todo, seen = ['feature_groups.py', 'features.py'], set()
    while todo:
        name = todo.pop()
        if name in seen:
            continue
        seen.add(name)
        tree = ast.parse(open(os.path.join(src_dir, name), encoding='utf-8').read())
        base = os.path.dirname(name)
        for node in tree.body:                                   # nur Modulebene
            if not isinstance(node, ast.ImportFrom) or not node.level or not node.module:
                continue
            pkg = base
            for _ in range(node.level - 1):
                pkg = os.path.dirname(pkg)
            target = os.path.normpath(os.path.join(pkg, *node.module.split('.')) + '.py')
            if not os.path.exists(os.path.join(src_dir, target)):
                continue
            if target not in covered:
                missing.add(target)
            elif target in ('activity.py', 'feature_groups.py', 'features.py'):
                todo.append(target)
    assert not missing, f"in experiment.TABLE_CODE fehlen: {sorted(missing)}"


def test_run_tour_base_with_recipe(tmp_path, monkeypatch):
    """--base mit eigenem Datenstand (#53): die Basis bekommt ihren Rezept-Frame wie eine Variante."""
    import src.models.gbdt as gbdt

    raw = synthetic_matches(years=(2017, 2018, 2019, 2020), per_month=30, n_players=30)
    monkeypatch.setattr(experiment, 'make_predictors', lambda *a, **k: _shrink(make_predictors(*a, **k)))
    monkeypatch.setattr(gbdt.SharedTable, '__init__', _with_root(gbdt.SharedTable.__init__, tmp_path))
    preds, table, _ = experiment.run_tour(raw, ['gbdt'], (2020, 2020), refit='year', n_boot=50, data_start=2018,
                                          log=lambda *a: None, base='gbdt:history=2017')
    assert set(table['model']) == {'gbdt'}
    assert preds['p_gbdt:history=2017'].notna().mean() > 0.95
