"""Erfundene Daten für #195: Preise anhängen, Schieflage, kein Blick in die Zukunft, Regeln aus dem Vorabprotokoll."""
import numpy as np
import pandas as pd
import pytest

from src.evaluation import market_error as me
from src.evaluation import market_error_lower as low
from src.evaluation import vbt_prices as vp
from src.evaluation.predictors import power_fair, prepare_matches, sigmoid
from src.evaluation.vbt_audit import COLUMNS
from tests.test_evaluation import synthetic_matches

U = me.UNTERBAU


def frame(n=6000, effect=0.0, skew=0.0, seed=0, level='itf'):
    """Fertige Tabelle ab 03/2022. effect: Logit je SD im ersten Merkmal, skew: wahres b der Schieflage."""
    rng = np.random.default_rng(seed)
    day = pd.Timestamp('2022-03-01') + pd.to_timedelta(np.sort(rng.integers(0, 1700, n)), unit='D')
    x = pd.DataFrame(rng.normal(size=(n, len(me.COLUMNS))), columns=me.COLUMNS)
    z = rng.normal(0, 1, n)
    label = (rng.random(n) < sigmoid(z + skew * z * np.abs(z) + effect * x[me.COLUMNS[0]])).astype(int)
    f = pd.DataFrame({'match_id': [f'{level}{i}' for i in range(n)], 'date': day, 'tour': np.where(np.arange(n) % 2, 'atp', 'wta'),
                      'level': level, 'tourney_name': [f'T{i % 7}' for i in range(n)], 'player_a': 'a', 'player_b': 'b',
                      'label': label, 'status': 'completed', 'market_source': 'vbt', 'p_market': sigmoid(z),
                      'p_open': sigmoid(z), 'suspicious': False})
    return pd.concat([f, x], axis=1)


# ------------------------------------------------------------------ Vorabprotokoll

def test_registered_settings():
    """Die in #195 festgelegten Einstellungen. Wer sie ändert, braucht ein neues Experiment."""
    assert (U.levels, U.source, U.start, U.last_year, U.skew) == (('challenger', 'itf'), 'vbt', '2022-03-01', 2026, True)
    assert (U.gap_days, U.jump_until, me.MAX_JUMP) == (14, '2022-12-31', 0.10)
    assert (low.DECISION, low.REPORT, low.MIN_MATCHES, low.MIN_QUARTERS) == ((2023, 2024), (2025, 2026), 8000, 6)
    assert (low.NOISE_LL, low.TOO_GOOD, low.RULED_OUT) == (0.0007, -0.010, -0.0015)


def test_main_tour_setup_is_unchanged():
    h = me.HAUPTTOUR
    assert (h.levels, h.source, h.start, h.last_year) == (('main',), 'ps', '2013-01-01', 2024)
    assert (h.skew, h.gap_days, h.jump_until, h.path) == (False, 0, None, None)


# ------------------------------------------------------------------ Preise

def vbt_file(raw, flip=()):
    """Anbieterzeilen zu den Rohzeilen, abwechselnd mit dem Sieger als Spieler 1 oder 2."""
    rows = []
    for i, m in enumerate(raw.to_dict('records')):
        first = i % 2 == 0
        w, l = m['winner_name'], m['loser_name']
        if i in flip:
            w, l = l, w
        day = pd.Timestamp(m['match_date'])
        quotes = [1.9, 2.0, 1.5, 2.6] if first else [2.0, 1.9, 2.6, 1.5]  # Sieger: Eröffnung 1,9, Schluss 1,5
        rows.append([i, day.strftime('%Y-%m-%d 10:00:00'), m['tourney_name'], m['tourney_id'], 'ITF', 'atp', 'Dur', 4,
                     w if first else l, 1, l if first else w, 2, *quotes, 1 if first else 2, m['score'], 90])
    return pd.DataFrame(rows, columns=COLUMNS)


@pytest.fixture()
def linked(tmp_path):
    raw = synthetic_matches(years=(2022,), per_month=4, n_players=40, seed=3)
    raw['level'], raw['source'] = 'itf', 'sackmann'
    for c in ('winner_name', 'loser_name'):  # die Suche vergleicht Buchstaben, 'Player 03' hat keinen Nachnamen
        raw[c] = raw[c].map(lambda n: f"Max Kal{chr(97 + int(n[-2:]) // 10)}{chr(97 + int(n[-2:]) % 10)}er")
    flip = (5,)
    from src.evaluation.vbt_audit import load_vbt
    vbt_file(raw, flip).to_csv(tmp_path / '2022.csv', sep=';', index=False, encoding='utf-8-sig')
    prices = vp.link(raw, load_vbt(tmp_path, years=[2022]), 'atp')
    return raw, prices


def test_prices_follow_the_player_not_the_column(linked):
    raw, prices = linked
    assert len(prices) > 0.8 * len(raw)
    m = vp.attach(prepare_matches(raw), prices)
    got = m[m['market_source'].eq('vbt')]
    assert len(got) == len(prices) and got['label'].nunique() == 2
    won = got['label'].eq(1)
    close, opened = power_fair(1.5, 2.6), power_fair(1.9, 2.0)
    np.testing.assert_allclose(got.loc[won, 'p_market_fair'], close)
    np.testing.assert_allclose(got.loc[~won, 'p_market_fair'], 1 - close)
    np.testing.assert_allclose(got.loc[won, 'p_open'], opened)
    assert m.loc[m['market_source'].eq('none'), 'p_market_fair'].isna().all()  # kein Ersatz durch Pinnacle


def test_other_winner_and_foreign_ids_are_rejected(linked):
    raw, prices = linked
    assert vp.match_ids(raw)[5] not in set(prices['match_id'])
    with pytest.raises(ValueError):
        vp.attach(prepare_matches(raw), prices.assign(match_id='x'))


def test_sample_takes_only_priced_lower_levels(linked):
    raw, prices = linked
    raw = raw.copy()
    raw.loc[raw.index[:10], 'level'] = 'main'
    m = vp.attach(prepare_matches(raw), prices)
    got = m[me.in_sample(m, U)]
    assert set(got['level']) == {'itf'} and set(got['market_source']) == {'vbt'}
    assert got['date'].min() >= pd.Timestamp('2022-03-01') and len(got) > 20
    table = me.build(m, True, U)
    assert table['p_open'].notna().all() and len(table) == len(got)


# ------------------------------------------------------------------ Modell

def test_walk_uses_only_the_past():
    f = frame()
    cols = [f'p_{me.VARIANT}', f'p_{me.SKEW}']
    base = me.walk(f, 2023, 2023, U).set_index('match_id')[cols]
    changed = f.copy()
    late = changed['date'] >= pd.Timestamp('2023-04-01') - pd.Timedelta(days=14)  # auch der Abstand bleibt ungesehen
    changed.loc[late, 'label'] = 1 - changed.loc[late, 'label']
    new = me.walk(changed, 2023, 2023, U).set_index('match_id')[cols]
    seen = f.loc[f['date'].between('2023-01-01', '2023-06-30'), 'match_id']
    pd.testing.assert_frame_equal(new.loc[seen], base.loc[seen])
    rest = ~new.index.isin(seen)
    assert not np.allclose(new[rest], base[rest])


def test_jumps_leave_training_only_in_2022():
    f = frame(2000)
    f['p_open'] = 1 - f['p_market']
    kept = me.training_rows(f, pd.Timestamp('2024-01-01'), U)
    early = kept['date'] <= '2022-12-31'
    assert (kept.loc[early, 'p_market'] - kept.loc[early, 'p_open']).abs().max() <= me.MAX_JUMP
    assert (kept.loc[~early, 'p_market'] - kept.loc[~early, 'p_open']).abs().max() > me.MAX_JUMP
    assert kept['date'].max() < pd.Timestamp('2023-12-18')


def test_swapping_players_mirrors_both_corrections():
    f = frame(2000, effect=0.3, skew=0.1)
    train, test = f[:1500], f[1500:]
    swapped = test.assign(p_market=1 - test['p_market'])
    swapped[me.COLUMNS] *= -1
    np.testing.assert_allclose(me.correction(train, swapped, True), -me.correction(train, test, True), atol=1e-9)
    np.testing.assert_allclose(me.skew_correction(train, swapped), -me.skew_correction(train, test), atol=1e-9)


@pytest.mark.parametrize('effect, skew, better', [(0.4, 0.0, True), (0.0, 0.25, False)])
def test_second_comparison_separates_knowledge_from_skew(effect, skew, better):
    """Reine Schieflage schlägt den Preis, aber nicht den korrigierten Preis. Ein echtes Merkmal schlägt beide."""
    p = me.walk(frame(16000, effect, skew), 2023, 2024, U)
    assert low.compare(p, 'itf', 'market', n_boot=300)['ci_high'] < 0
    assert (low.compare(p, 'itf', me.SKEW, n_boot=300)['ci_high'] < 0) == better


# ------------------------------------------------------------------ Urteil und Log

def row(diff, lo, hi, quarters='7/8'):
    return {'mean_diff': diff, 'ci_low': lo, 'ci_high': hi, 'quarters_better': quarters}


@pytest.mark.parametrize('price, skew, p, expected', [
    (row(-.002, -.003, -.001), row(-.002, -.003, -.001), .01, 'gut'),
    (row(-.002, -.003, -.001), row(-.002, -.003, -.001), .06, 'unklar'),            # Holm verfehlt
    (row(-.002, -.003, -.001, '5/8'), row(-.002, -.003, -.001), .01, 'unklar'),
    (row(-.002, -.003, -.001), row(-.0002, -.001, .0006), .6, 'nur Schieflage'),
    (row(-.0005, -.0015, .0005), row(-.0005, -.0015, .0005), .3, 'unklar'),
    (row(.0002, -.001, .0014), row(.0002, -.001, .0014), .7, 'schlecht'),
    (row(.0002, -.002, .0024), row(.0002, -.002, .0024), .7, 'unklar'),             # schließt -0,0015 nicht aus
    (row(-.012, -.014, -.01), row(-.011, -.013, -.009), .001, 'verdächtig'),
])
def test_verdict(price, skew, p, expected):
    assert low.verdict(price, skew, p)[0] == expected


def test_holm():
    assert low.holm({'a': .04, 'b': .01}) == {'b': .02, 'a': .04}
    assert low.holm({'a': .03, 'b': .04}) == {'a': .06, 'b': .06}


def test_run_logs_both_tests_and_comparisons(tmp_path, monkeypatch):
    monkeypatch.setattr(low, 'MIN_MATCHES', 100)
    monkeypatch.setattr(low, 'N_BOOT', 50)
    monkeypatch.setattr(low, 'CSV_PATH', str(tmp_path / 'out.csv'))
    setup = me.Setup(**{**U.__dict__, 'path': str(tmp_path / '{tour}_{kind}.parquet')})
    monkeypatch.setattr(low, 'UNTERBAU', setup)
    logged = []
    monkeypatch.setattr(low, 'append_log', logged.extend)
    monkeypatch.setattr(low, 'update_doc', lambda: None)
    both = pd.concat([frame(3000, level='itf'), frame(3000, seed=1, level='challenger')])
    for tour in low.TOURS:
        me.save(both[both['tour'].eq(tour)].reset_index(drop=True), setup.table_path(tour, 'live'), commit='abc', daten='d',
                cpu_s=1, uhr_s=1)
    with pytest.raises(SystemExit):
        low.run(195, 'neu')
    assert not logged
    low.run(195, 'abc')
    assert [(r['variante'], r['basis']) for r in logged] == [
        (f'{me.VARIANT}.{level}', basis) for level in ('challenger', 'itf') for basis in low.BASES.values()]
    cuts = pd.read_csv(tmp_path / 'out.csv')
    assert {'Gesamt', 'ATP', 'WTA', '2025 (Bericht)', 'ohne die fünf besten Turnierwochen'} <= set(cuts['schnitt'])
    monkeypatch.setattr(low, 'MIN_MATCHES', 10 ** 6)
    with pytest.raises(SystemExit):
        low.run(195, 'abc')
