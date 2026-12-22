"""Synthetische Daten für #162: kein Blick in die Zukunft, Spiegelung A/B, Live-Lücken, Log."""
import numpy as np
import pandas as pd
import pytest

from src.evaluation import market_error as me
from src.evaluation.predictors import prepare_matches, sigmoid
from tests.test_evaluation import synthetic_matches


@pytest.fixture(scope="module")
def raw():
    df = synthetic_matches(years=(2020, 2021), per_month=12, n_players=10, seed=5)
    rng = np.random.default_rng(2)
    for side in ('w', 'l'):
        df[f'{side}_svpt'], df[f'{side}_1stIn'] = 80, 50
        df[f'{side}_1stWon'], df[f'{side}_2ndWon'] = rng.integers(30, 42, len(df)), rng.integers(10, 20, len(df))
        df[f'{side}_ace'], df[f'{side}_df'] = rng.integers(0, 12, len(df)), rng.integers(0, 6, len(df))
        df[f'{side}_bpFaced'], df[f'{side}_bpSaved'] = 6, rng.integers(1, 6, len(df))
    df['level'] = np.where(np.arange(len(df)) % 4 == 0, 'challenger', 'main')
    df['court'], df['best_of'], df['minutes'] = 'Indoor', 3, 90
    return df


@pytest.fixture(scope="module")
def table(raw):
    return me.build(prepare_matches(raw), live=False)


def frame(n=900, effect=0.0, seed=0, start='2020-01-01', days=730):
    """Fertige Tabelle mit fairem Markt; effect: so viel Logit je SD fehlt dem Markt im ersten Merkmal."""
    rng = np.random.default_rng(seed)
    day = pd.Timestamp(start) + pd.to_timedelta(np.sort(rng.integers(0, days, n)), unit='D')
    x = pd.DataFrame(rng.normal(size=(n, len(me.COLUMNS))), columns=me.COLUMNS)
    market = rng.normal(0, 1, n)
    label = (rng.random(n) < sigmoid(market + effect * x[me.COLUMNS[0]])).astype(int)
    f = pd.DataFrame({'match_id': [str(i) for i in range(n)], 'date': day, 'tour': 'atp', 'level': 'main',
                      'tourney_name': [f'T{i % 7}' for i in range(n)], 'player_a': 'a', 'player_b': 'b', 'label': label,
                      'status': 'completed', 'market_source': 'ps', 'p_market': sigmoid(market), 'suspicious': False})
    return pd.concat([f, x], axis=1)


# ------------------------------------------------------------------ Vorabprotokoll

def test_registered_settings():
    """Die in #162 festgelegten Einstellungen. Wer sie ändert, braucht ein neues Experiment."""
    assert len(me.COLUMNS) == 96 and not [c for c in me.COLUMNS if c.startswith('mkt_')]
    assert (me.L2, me.CLIP, me.TRAIN_START, me.DEV, me.DECISIVE) == (3000.0, 5.0, 2013, (2021, 2024), ('atp', 'live'))
    assert (me.SUSPICIOUS_DAYS, me.N_BOOT) == (21, 2000)
    assert me.MASKS['atp'] == ({'itf': 1.0, 'challenger': 0.37}, {'itf': 1.0, 'challenger': 0.37, 'main': 0.14})
    assert me.MASKS['wta'] == ({'itf': 1.0, 'main': 0.42}, {'itf': 1.0, 'main': 0.42})


# ------------------------------------------------------------------ Tabelle

def test_sample_is_priced_main_tour(raw, table):
    m = prepare_matches(raw)
    assert set(table['level']) == {'main'} and set(table['market_source']) == {'ps'}
    assert not table['status'].eq('W/O').any()
    assert len(table) == ((m['level'] == 'main') & (m['status'] != 'W/O')).sum()
    assert list(table[me.COLUMNS]) == me.COLUMNS
    assert table['elo2_diff'].abs().sum() > 0 and table['spw_diff'].abs().sum() > 0


def test_truncation_does_not_change_table(raw, table):
    early = me.build(prepare_matches(raw[raw['match_date'] < '20210301']), live=False).set_index('match_id')
    assert 50 < len(early) < len(table)
    pd.testing.assert_frame_equal(table.set_index('match_id').loc[early.index], early)


def test_own_result_does_not_leak(raw, table):
    """Score, Stats und Dauer des letzten Matches ändern dessen eigene Merkmale nicht, auch nicht sein Sieger."""
    last = table.iloc[-1]
    hit = (raw['match_date'] == last['date'].strftime('%Y%m%d')) & raw['winner_name'].isin([last.player_a, last.player_b]) \
        & raw['loser_name'].isin([last.player_a, last.player_b])
    assert hit.sum() == 1
    changed = raw.copy()
    changed.loc[hit, ['score', 'minutes', 'w_ace', 'w_svpt', 'l_1stWon']] = ['7-6 6-7 7-6', 300, 40, 200, 5]
    pairs = [('winner_name', 'loser_name'), ('winner_rank', 'loser_rank'), ('PSW', 'PSL')]
    for w, l in pairs:
        changed.loc[hit, [w, l]] = raw.loc[hit, [l, w]].to_numpy()
    new = me.build(prepare_matches(changed), live=False)
    new = new[(new['date'] == last['date']) & new['player_a'].isin([last.player_a, last.player_b])
              & new['player_b'].isin([last.player_a, last.player_b])].iloc[0]
    sign = 1 if new['player_a'] == last['player_a'] else -1  # die A/B-Zuordnung hängt am Match-Schlüssel
    np.testing.assert_allclose(new[me.COLUMNS].astype(float), sign * last[me.COLUMNS].astype(float), atol=1e-9)
    assert (new['p_market'] if sign == 1 else 1 - new['p_market']) == pytest.approx(last['p_market'])


def test_live_hides_court_only_from_dev_on(raw, table):
    live = me.build(prepare_matches(raw), live=True)
    dev = live['date'].dt.year >= me.DEV[0]
    assert live.loc[dev, me.COURT_COLUMNS].isna().all().all()
    pd.testing.assert_frame_equal(live[~dev], table[~dev])
    pd.testing.assert_frame_equal(live.drop(columns=me.COURT_COLUMNS), table.drop(columns=me.COURT_COLUMNS))


def test_suspicious_rows():
    def row(day, start, rnd, w, l, name='Rom', tid='1'):
        return {'match_date': day, 'tourney_date': start, 'round': rnd, 'winner_name': w, 'loser_name': l,
                'tourney_name': name, 'tourney_id': tid, 'match_num': 1, 'surface': 'Clay', 'tour': 'atp',
                'level': 'main', 'score': '6-4 6-4', 'winner_rank': 5, 'loser_rank': 9, 'PSW': 1.8, 'PSL': 2.1}
    rows = [row('20210510', '20210510', 'R32', 'a', 'b'),                          # sauber
            row('20210511', '20210510', 'R32', 'a', 'b'),                          # dieselbe Begegnung noch einmal
            row('20210512', '20210510', 'QF', 'c', 'd', tid='x', name='Lyon'),
            row('20210513', '20210510', 'R16', 'c', 'e', tid='y', name='Lyon'),    # spätere Runde steht davor
            row('20210601', '20210531', 'R32', 'g', 'h', name='Paris', tid='2'),
            row('20210602', '20210524', 'F', 'g', 'i', name='Genf', tid='3'),      # später gestartetes Turnier davor
            row('20210610', '20210607', 'R32', 'a', 'b', name='Halle', tid='4')]   # neues Turnier, gleiche Gegner: sauber
    m = prepare_matches(pd.DataFrame(rows))
    hit = me.suspicious(m, me.in_sample(m))
    assert sorted(m.loc[hit, 'date'].dt.strftime('%m%d')) == ['0511', '0513', '0602']


# ------------------------------------------------------------------ Modell

def test_walk_uses_only_the_past():
    f = frame()
    base = me.walk(f, 2021, 2021).set_index('match_id')[f'p_{me.VARIANT}']
    changed = f.copy()
    late = changed['date'] >= '2021-04-01'
    changed.loc[late, 'label'] = 1 - changed.loc[late, 'label']
    changed.loc[late, me.COLUMNS] *= 50
    new = me.walk(changed, 2021, 2021).set_index('match_id')[f'p_{me.VARIANT}']
    q1 = f.loc[f['date'].between('2021-01-01', '2021-03-31'), 'match_id']
    assert len(q1) > 20
    pd.testing.assert_series_equal(new[q1], base[q1])
    assert not np.allclose(new[~new.index.isin(q1)], base[~base.index.isin(q1)])


def test_correction_is_antisymmetric_and_ignores_missing():
    f = frame(400)
    train, test = f[:300], f[300:].copy()
    flipped = test.copy()
    flipped[me.COLUMNS] *= -1
    np.testing.assert_allclose(me.correction(train, flipped), -me.correction(train, test), atol=1e-12)
    test[me.COLUMNS] = np.nan
    np.testing.assert_array_equal(me.correction(train, test), 0)
    empty = train.copy()
    empty[me.COLUMNS[1]] = np.nan  # Merkmal ohne einen einzigen Wert im Training
    assert np.isfinite(me.correction(empty, f[300:])).all()


def test_finds_planted_effect_and_nothing_else():
    planted = me.compare(me.walk(frame(12000, effect=0.4), 2021, 2021), n_boot=300).set_index('scope').loc['main']
    assert planted['mean_diff'] < -0.005 and planted['ci_high'] < 0
    fair = me.compare(me.walk(frame(12000), 2021, 2021), n_boot=300).set_index('scope').loc['main']
    assert fair['ci_high'] > 0 and abs(fair['mean_diff']) < 0.005


# ------------------------------------------------------------------ Entscheidung, Log

def test_only_atp_live_decides(monkeypatch):
    monkeypatch.setattr(me, 'N_BOOT', 50)
    f = frame(3000, start='2020-01-01', days=1800)
    f.loc[:20, 'suspicious'] = True
    decided = me.evaluate(f, 'atp', 'live')
    assert decided[1][0] != 'Vergleich, keine Entscheidung'
    for tour, kind in (('atp', 'voll'), ('wta', 'live'), ('wta', 'voll')):
        assert me.evaluate(f, tour, kind)[1][0] == 'Vergleich, keine Entscheidung'
    extra = decided[2].set_index('schnitt')
    assert {'Gesamt', '2021', '2024', 'KI player_week', 'mit verdächtigen Zeilen'} <= set(extra.index)


def test_log_needs_all_tables_from_this_commit(tmp_path, monkeypatch):
    monkeypatch.setattr(me, 'TABLE_PATH', str(tmp_path / '{tour}_{kind}.parquet'))
    monkeypatch.setattr(me, 'CSV_PATH', str(tmp_path / 'out.csv'))
    monkeypatch.setattr(me, 'git_commit', lambda: 'abc')
    monkeypatch.setattr(me, 'N_BOOT', 50)
    logged = []
    monkeypatch.setattr(me, 'append_log', logged.extend)
    monkeypatch.setattr(me, 'update_doc', lambda: None)
    f = frame(1500, days=1800)
    for tour in me.TOURS:
        for kind in me.KINDS:
            me.save(f.copy(), me.TABLE_PATH.format(tour=tour, kind=kind), commit='abc', daten='d', cpu_s=1, uhr_s=1)
    me.main(['--issue', '162'])
    assert [(r['tour'], r['issue'], r['basis']) for r in logged] == [(t, 162, me.BASIS) for t in ('atp', 'atp', 'wta', 'wta')]
    assert sum(r['entscheidung'] != 'Vergleich, keine Entscheidung' for r in logged) == 1
    me.save(f.copy(), me.TABLE_PATH.format(tour='wta', kind='voll'), commit='alt', daten='d', cpu_s=1, uhr_s=1)
    logged.clear()
    with pytest.raises(SystemExit):
        me.main(['--issue', '162'])
    assert not logged
