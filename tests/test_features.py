"""
Die flache Feature-Tabelle (src/features.py) darf nur Daten VOR dem Match benutzen.
Erzwungen über zwei Eigenschaften:
  - Abschneiden: Features einer Zeile ändern sich nicht, wenn alle späteren Matches fehlen.
  - Ergebnis: Das Ergebnis eines Matches (und aller späteren) ändert seine eigenen Features nicht.
"""
import numpy as np
import pandas as pd
import pytest

from src.evaluation.predictors import prepare_matches
from src.feature_groups import GROUP_MATCH_FEATURES, GROUP_PLAYER_FEATURES, GROUPS, group_columns
from src.features import (KEY_COLUMNS, MINUTES_PER_GAME, PLAYER_FEATURES, SCORE_GAPS, TYPICAL_MATCHES, FeatureBuilder,
                          age_years, feature_table, is_home, is_walkover)
from tests.test_evaluation import synthetic_matches


@pytest.fixture(scope="module")
def raw():
    df = synthetic_matches(years=(2020,), per_month=15, n_players=12, seed=3)
    rng = np.random.default_rng(0)
    df['minutes'] = rng.integers(60, 200, len(df))
    df['score'] = np.where(df['status'] == 'W/O', 'W/O', np.where(df['status'] == 'RET', '6-4 2-1 RET', '7-6(4) 3-6 6-2'))
    df['winner_ioc'] = 'GER'
    df['loser_ioc'] = 'FRA'
    df['tourney_ioc'] = np.where(np.arange(len(df)) % 2, 'GER', 'FRA')
    df['winner_dob'] = '19990101'
    df['loser_dob'] = '20010101'
    df['court'] = 'Indoor'
    df['best_of'] = 3
    return df


def _features(df):
    return feature_table(prepare_matches(df)).set_index('match_id')


def _values(t):
    return t.drop(columns=[c for c in KEY_COLUMNS if c in t.columns]).astype(float)


def test_truncation_does_not_change_features(raw):
    full = _features(raw)
    cut_day = '20200615'
    early = _features(raw[raw['match_date'] < cut_day])
    pd.testing.assert_frame_equal(_values(full.loc[early.index]), _values(early))


def test_outcome_does_not_leak(raw):
    order = prepare_matches(raw)
    k = len(order) // 2
    # Ab Match k (in echter Reihenfolge) alle Ergebnisse umdrehen: Sieger <-> Verlierer, Quoten mit
    later = set(zip(order.loc[k:, 'tourney_id'], order.loc[k:, 'match_num']))
    sel = np.array([(t, n) in later for t, n in zip(raw['tourney_id'], raw['match_num'])])
    flipped = raw.copy()
    for w, l in (('winner_name', 'loser_name'), ('winner_rank', 'loser_rank'), ('winner_ioc', 'loser_ioc'),
                 ('winner_dob', 'loser_dob'), ('PSW', 'PSL'), ('B365W', 'B365L'), ('AvgW', 'AvgL')):
        flipped.loc[sel, [w, l]] = raw.loc[sel, [l, w]].to_numpy()

    def by_match(df):
        t = feature_table(prepare_matches(df))
        m = prepare_matches(df)
        return {(tid, num): row for tid, num, row in zip(m['tourney_id'], m['match_num'], t.to_dict('records'))}

    a, b = by_match(raw), by_match(flipped)
    for key in list(zip(order['tourney_id'], order['match_num']))[:k + 1]:
        mine, other = a[key], b[key]
        # A/B-Zuordnung hängt am Sieger und kann sich mit dem Umdrehen ändern
        same = mine['player_a'] == other['player_a']
        for f in PLAYER_FEATURES:
            expected = mine[f'{f}_a'] if same else mine[f'{f}_b']
            assert other[f'{f}_a'] == pytest.approx(expected, nan_ok=True), (key, f)


def test_feature_values(raw):
    t = _features(raw)
    assert t['h2h_pct_a'].between(0, 1).all()
    assert (t['fatigue_matches_14d_a'] >= t['fatigue_matches_7d_a']).all()
    assert t['indoor'].eq(1).all()
    played = t[t['n_matches_a'] > 0]
    assert played['win_rate_a'].between(0, 1).all()
    assert set(t['home_a'].unique()) <= {0, 1}
    assert (t['age_a'] > 18).all()
    first = t.sort_values('date').iloc[0]
    assert first['n_matches_a'] == 0 and np.isnan(first['win_rate_a'])


def test_later_round_without_date_does_not_leak():
    """
    Issue #76: R32 mit echtem Datum, R16 und QF nur mit dem Turnierstart. Die Features der R32 dürfen die späteren
    Runden nicht kennen (vorher sortierten R16 und QF davor: n_matches, Müdigkeit und Form zählten sie mit).
    """
    base = dict(tourney_id='t', tourney_name='Open', surface='Hard', tourney_date='20240101', score='6-4 6-4',
                status='completed', winner_rank=10, loser_rank=20, tour='atp')
    raw = pd.DataFrame([
        {**base, 'match_date': '20240103', 'match_num': 1, 'round': 'R32', 'winner_name': 'A', 'loser_name': 'B'},
        {**base, 'match_date': '', 'match_num': 2, 'round': 'R16', 'winner_name': 'A', 'loser_name': 'C'},
        {**base, 'match_date': '', 'match_num': 3, 'round': 'QF', 'winner_name': 'A', 'loser_name': 'D'},
    ])
    m = prepare_matches(raw)
    t = feature_table(m)
    t['round'] = m['round'].to_numpy()
    r32 = t[t['round'] == 'R32'].iloc[0]
    side = 'a' if r32['player_a'] == 'A' else 'b'
    assert r32[f'n_matches_{side}'] == 0
    assert r32[f'fatigue_matches_7d_{side}'] == 0
    qf = t[t['round'] == 'QF'].iloc[0]
    assert qf[f"n_matches_{'a' if qf['player_a'] == 'A' else 'b'}"] == 2


def test_helpers_moved_from_preprocessing():
    """Die aus preprocessing.py umgezogenen Helfer (#91) verhalten sich wie vorher."""
    assert age_years('20000110', pd.Timestamp('2024-01-10')) == pytest.approx(24.0, abs=1e-3)
    assert age_years(float('nan'), pd.Timestamp('2024-01-10')) is None
    assert age_years('2000011', pd.Timestamp('2024-01-10')) is None
    assert age_years('20001340', pd.Timestamp('2024-01-10')) is None
    assert (is_home('GER', 'GER'), is_home('GER', 'FRA'), is_home('GER', '')) == (1, 0, 0)
    assert is_walkover({'status': 'W/O'}) and is_walkover({'score': 'W/O'})
    assert not is_walkover({'status': 'RET', 'score': '6-4 2-1 RET'})



# ------------------------------------------------------------------ Zusatzgruppen (src/feature_groups.py)

STAT_PAIRS = [(f'w_{k}', f'l_{k}') for k in ('ace', 'df', 'svpt', '1stIn', '1stWon', '2ndWon', 'bpSaved', 'bpFaced')]
ENTRY_PAIRS = [(f'winner_{k}', f'loser_{k}') for k in ('seed', 'entry', 'rank_points')]


@pytest.fixture(scope="module")
def raw_stats(raw):
    df = raw.copy()
    rng = np.random.default_rng(1)
    n = len(df)
    for side in ('w', 'l'):
        svpt = rng.integers(50, 110, n)
        first_in = (svpt * rng.uniform(0.5, 0.7, n)).astype(int)
        df[f'{side}_svpt'] = svpt
        df[f'{side}_1stIn'] = first_in
        df[f'{side}_1stWon'] = (first_in * rng.uniform(0.6, 0.8, n)).astype(int)
        df[f'{side}_2ndWon'] = ((svpt - first_in) * rng.uniform(0.4, 0.6, n)).astype(int)
        df[f'{side}_ace'] = rng.integers(0, 15, n)
        df[f'{side}_df'] = rng.integers(0, 6, n)
        df[f'{side}_bpFaced'] = rng.integers(1, 12, n)
        df[f'{side}_bpSaved'] = (df[f'{side}_bpFaced'] * rng.uniform(0.3, 0.9, n)).astype(int)
    # Jedes fünfte Match ohne Stats (wie ITF vor 2025 oder alles nach Juni 2026)
    df.loc[df.index % 5 == 0, [c for pair in STAT_PAIRS for c in pair]] = np.nan
    # Kontext (#51): Runden samt Qualifikation, Kategorien, Best-of-5 bei Grand Slams; jede siebte Runde fehlt (Markt)
    i = np.arange(n)
    df['round'] = np.array(['Q1', 'Q2', 'R128', 'R64', 'R32', 'R16', 'QF', 'SF', 'F'])[i % 9]
    df.loc[i % 7 == 0, 'round'] = np.nan
    df['tourney_level'] = np.array(['G', 'A', 'M', 'C', '15', 'ITF'])[(df['match_date'].str[4:6].astype(int)) % 6]
    df['level'] = df['tourney_level'].map({'G': 'main', 'A': 'main', 'M': 'main', 'C': 'challenger'}).fillna('itf')
    df['tourney_name'] = np.where(df['tourney_level'] == 'ITF', 'M25 Somewhere', df['tourney_name'])
    df['best_of'] = np.where(df['tourney_level'] == 'G', 5, 3)
    # Entry-Spalten aus #46 (Sackmann-Namen), mit Lücken
    df['winner_seed'] = np.where(i % 3 == 0, rng.integers(1, 17, n), np.nan)
    df['loser_seed'] = np.where(i % 4 == 0, rng.integers(1, 17, n), np.nan)
    df['winner_entry'] = np.array(['', 'Q', 'WC', 'LL', 'PR', ''])[i % 6]
    df['loser_entry'] = np.array(['Q', '', '', 'WC', '', 'SE'])[i % 6]
    df['winner_rank_points'] = rng.integers(0, 5000, n).astype(float)
    df['loser_rank_points'] = np.where(i % 5 == 0, np.nan, rng.integers(0, 5000, n))
    df['draw_size'] = np.where(df['tourney_level'] == 'G', 128, 32)
    return df


def _group_features(df):
    return feature_table(prepare_matches(df), groups=GROUPS).set_index('match_id')


def test_groups_leave_base_features_unchanged(raw_stats):
    base, full = _features(raw_stats), _group_features(raw_stats)
    pd.testing.assert_frame_equal(full[base.columns], base)
    assert list(full.columns) == list(base.columns) + group_columns(GROUPS)
    assert full[group_columns(GROUPS)].dtypes.eq(np.float64).all()  # wie die Basis, keine stille Rundung (#80)


def test_groups_truncation_does_not_change_features(raw_stats):
    full = _group_features(raw_stats)
    early = _group_features(raw_stats[raw_stats['match_date'] < '20200615'])
    pd.testing.assert_frame_equal(_values(full.loc[early.index]), _values(early))


def test_groups_outcome_stats_and_price_do_not_leak(raw_stats):
    order = prepare_matches(raw_stats)
    k = len(order) // 2
    later = set(zip(order.loc[k:, 'tourney_id'], order.loc[k:, 'match_num']))
    sel = np.array([(t, n) in later for t, n in zip(raw_stats['tourney_id'], raw_stats['match_num'])])
    # Ab Match k: Sieger <-> Verlierer samt Stats und Quoten, dazu andere Stats und ein anderer Spielstand
    changed = raw_stats.copy()
    for w, l in [('winner_name', 'loser_name'), ('winner_rank', 'loser_rank'), ('PSW', 'PSL'), ('B365W', 'B365L'),
                 ('AvgW', 'AvgL')] + STAT_PAIRS + ENTRY_PAIRS:
        changed.loc[sel, [w, l]] = raw_stats.loc[sel, [l, w]].to_numpy()
    changed.loc[sel, 'w_1stWon'] = changed.loc[sel, 'w_1stWon'] * 0.5
    changed.loc[sel & (changed['status'] == 'completed'), 'score'] = '6-0 6-0'

    def by_match(df):
        m = prepare_matches(df)
        t = feature_table(m, groups=GROUPS)
        return {(tid, num): row for tid, num, row in zip(m['tourney_id'], m['match_num'], t.to_dict('records'))}

    a, b = by_match(raw_stats), by_match(changed)
    player = [f for g in GROUPS for f in GROUP_PLAYER_FEATURES[g]]
    probs = [c for g in GROUPS for c in GROUP_MATCH_FEATURES.get(g, [])]
    for key in list(zip(order['tourney_id'], order['match_num']))[:k + 1]:
        mine, other = a[key], b[key]
        same = mine['player_a'] == other['player_a']
        for f in player:
            expected = mine[f'{f}_a'] if same else mine[f'{f}_b']
            assert other[f'{f}_a'] == pytest.approx(expected, nan_ok=True, abs=1e-4), (key, f)
        for c in probs:  # Wahrscheinlichkeiten für A drehen sich mit, die übrigen Match-Features nicht
            expected = mine[c] if same or not c.endswith('_a') else 1 - mine[c]
            assert other[c] == pytest.approx(expected, nan_ok=True, abs=1e-5), (key, c)
    # Gegenprobe: nach Match k unterscheiden sich die Features (sonst würde der Test nichts prüfen)
    late = list(zip(order['tourney_id'], order['match_num']))[-1]
    assert a[late]['spw_a'] != pytest.approx(b[late]['spw_a'], abs=1e-6) or \
        a[late]['spw_b'] != pytest.approx(b[late]['spw_b'], abs=1e-6)


def test_group_values(raw_stats):
    t = _group_features(raw_stats).sort_values('date')
    first, last = t.iloc[0], t.iloc[-1]
    assert first['stat_matches_a'] == 0 and np.isnan(first['spw_a']) and np.isnan(first['form_res_5_a'])
    assert first['elo_set_a'] == 1500 and first['elo_set_prob_a'] == pytest.approx(0.5)
    assert np.isnan(first['mkt_elo_a']) and first['mkt_n_a'] == 0 and np.isnan(first['mkt_prob_a'])
    seen = t[t['stat_matches_a'] > 0]
    for c in ('spw_a', 'rpw_a', 'first_in_a', 'first_won_a', 'second_won_a', 'bp_saved_a', 'spw_ewm_a'):
        assert seen[c].between(0, 1).all(), c
    assert t['stat_matches_a'].max() == 20  # Fenster STAT_WINDOW
    assert seen['spw_adj_a'].notna().any() and seen['spw_adj_a'].abs().max() < 0.5
    assert t['form_res_10_a'].dropna().between(-1, 1).all()
    assert t['game_res_10_a'].notna().any()
    assert last['mkt_n_a'] > 5 and 0 < last['mkt_prob_a'] < 1
    assert (t['elo_trend_a'].abs() > 0).any()
    # Das Markt-Rating bildet den Markt ab: klare Korrelation mit der fairen Markt-Wahrscheinlichkeit des Matches
    m = prepare_matches(raw_stats).set_index('match_id')
    both = t['mkt_prob_a'].notna()
    assert np.corrcoef(t.loc[both, 'mkt_prob_a'], m.loc[t.index[both], 'p_market_fair'])[0, 1] > 0.5


def test_builder_row_matches_table(raw_stats):
    """FeatureBuilder.row (Live-Pfad) liefert dieselben Zusatzwerte wie die Tabelle."""
    m = prepare_matches(raw_stats)
    table = feature_table(m, groups=GROUPS)
    builder = FeatureBuilder(GROUPS)
    records = m.to_dict('records')
    for rec in records[:-1]:
        builder.update(rec)
    row = builder.row(records[-1])
    for c in group_columns(GROUPS):
        assert row[c] == pytest.approx(table.iloc[-1][c], nan_ok=True, abs=1e-3), c


def test_unknown_group_rejected():
    with pytest.raises(ValueError):
        FeatureBuilder(['nope'])


def test_gbdt_table_groups_on_slim_matches(raw_stats):
    """Backtest und Runner laden mit MODEL_COLUMNS (#80): die Stat-Spalten müssen dabei bleiben, sonst ist serve leer."""
    from src.evaluation.predictors import MODEL_COLUMNS
    from src.models.gbdt import FEATURES, gbdt_table
    slim = prepare_matches(raw_stats, columns=MODEL_COLUMNS)
    t = gbdt_table(slim, groups=GROUPS)
    assert list(t.columns[-len(group_columns(GROUPS)):]) == group_columns(GROUPS)
    assert t['spw_a'].notna().any() and t['form_res_10_a'].notna().any() and t['mkt_prob_a'].notna().any()
    assert t['round_ord'].notna().any() and t['tourney_cat'].notna().all() and t['cat_n_a'].gt(0).any()
    assert t['seeded_a'].gt(0).any() and t['log_pts_a'].notna().any() and t['draw_size_log2'].notna().all()
    base = gbdt_table(slim)
    pd.testing.assert_frame_equal(t[FEATURES], base[FEATURES])


# ------------------------------------------------------------------ Pausen und Comeback (#48, src/activity.py)

def _seq(matches):
    """Erfundene Matches (Datum, Sieger, Verlierer, Status) in je einem eigenen Turnier, Spielstand passend zum Status."""
    rows = []
    for i, (day, w, l, status) in enumerate(matches):
        score = {'W/O': 'W/O', 'RET': '6-4 2-1 RET'}.get(status, '6-4 6-4')
        rows.append(dict(tourney_id=f't{i}', tourney_name=f'Open {i}', surface='Hard', tourney_date=day,
                         match_date=day, match_num=1, round='R32', winner_name=w, loser_name=l, winner_rank=10,
                         loser_rank=20, tour='atp', score=score, status=status))
    return pd.DataFrame(rows)


def _side(row, player):
    return 'a' if row['player_a'] == player else 'b'


def _activity_table(raw):
    m = prepare_matches(raw)
    t = feature_table(m, groups=('activity',))
    t['match_date'] = m['date'].dt.strftime('%Y%m%d').to_numpy()
    return t.set_index('match_date')


def test_activity_counts_gap_comeback_and_walkover():
    raw = _seq([
        ('20230101', 'A', 'B', 'completed'),
        ('20230115', 'C', 'A', 'RET'),        # A verliert durch eigene Aufgabe
        ('20230201', 'A', 'C', 'completed'),
        ('20230210', 'B', 'A', 'W/O'),        # A tritt nicht an
        ('20230601', 'A', 'B', 'completed'),  # Rückkehr nach 120 Tagen ohne gespieltes Match
        ('20230610', 'A', 'C', 'completed'),
        ('20230620', 'B', 'A', 'completed'),
    ])
    t = _activity_table(raw)

    def val(day, f):
        row = t.loc[day]
        return row[f'{f}_{_side(row, "A")}']

    first = t.loc['20230101']
    assert val('20230101', 'act_365d') == 0 and np.isnan(val('20230101', 'act_gap_365'))
    assert val('20230101', 'rating_rd') == pytest.approx(350.0)
    # Vor dem W/O: drei gespielte Matches, eine Aufgabe, letzte Lücke 17 Tage
    assert val('20230210', 'act_30d') == 2 and val('20230210', 'act_365d') == 3
    assert val('20230210', 'retire_365') == 1 and val('20230210', 'wo_last') == 0
    # Rückkehr: das W/O zählt nicht als Match, wohl aber als abgegebenes Match
    assert val('20230601', 'act_90d') == 0 and val('20230601', 'act_365d') == 3
    assert val('20230601', 'wo_last') == 1 and val('20230601', 'wo_days') == 111
    assert val('20230601', 'comeback_days') == 0 and val('20230601', 'comeback_matches') == 0
    assert val('20230601', 'act_gap_365') == 120
    # Nach der Rückkehr
    assert val('20230610', 'wo_last') == 0 and val('20230610', 'wo_days') == 120
    assert val('20230610', 'comeback_days') == 9 and val('20230610', 'comeback_matches') == 1
    assert val('20230620', 'comeback_matches') == 2 and not np.isnan(val('20230620', 'comeback_res'))
    # Unsicherheit: nach der langen Pause größer als nach kurzer, sinkt mit jedem Match
    assert val('20230601', 'rating_rd') > val('20230610', 'rating_rd')
    assert val('20230115', 'rating_rd') < val('20230101', 'rating_rd')
    # Der Gegner beim W/O (B) bekommt kein Match gutgeschrieben
    row = t.loc['20230601']
    assert row[f'act_365d_{_side(row, "B")}'] == 1
    assert np.isnan(first[f'comeback_days_{_side(first, "A")}'])


def test_activity_own_walkover_and_status_do_not_leak():
    """Status und Ergebnis eines Matches (W/O, Aufgabe) ändern seine eigenen activity-Werte nicht, nur spätere."""
    games = [('20230101', 'A', 'B', 'completed'), ('20230301', 'A', 'B', 'completed'),
             ('20230310', 'A', 'C', 'completed')]
    base = _activity_table(_seq(games))
    for status in ('W/O', 'RET'):
        changed = list(games)
        changed[1] = ('20230301', 'B', 'A', status)
        t = _activity_table(_seq(changed))
        cols = [c for c in t.columns if c.startswith(tuple(f'{f}_' for f in GROUP_PLAYER_FEATURES['activity']))]
        for day in ('20230101', '20230301'):
            mine, other = base.loc[day], t.loc[day]
            for f in GROUP_PLAYER_FEATURES['activity']:
                assert other[f'{f}_{_side(other, "A")}'] == pytest.approx(mine[f'{f}_{_side(mine, "A")}'],
                                                                         nan_ok=True), (status, day, f)
        assert not t.loc['20230310', cols].equals(base.loc['20230310', cols])


def test_pause_elo_without_pause_terms_equals_elo2():
    """PauseElo ohne Abschlag und K-Bonus ist Elo2: elop_prob_a gleich elo2_prob_a."""
    from src.activity import PauseParams
    from src.feature_groups import GroupState
    raw = synthetic_matches(years=(2020,), per_month=15, n_players=12, seed=5)
    m = prepare_matches(raw)
    state = GroupState(('elop',))
    state.act.elo.pause = PauseParams(penalty=0.0, k_boost=0.0)
    builder = FeatureBuilder(('elop',))
    builder.extra = state
    t = feature_table(m, builder=builder)
    np.testing.assert_allclose(t['elop_prob_a'], m['elo2_prob_a'], atol=1e-9)


def test_pause_elo_penalises_return():
    from src.activity import PAUSE_PARAMS, PauseElo
    from src.elo import expected
    elo = PauseElo()
    d = pd.Timestamp
    for day in ('2023-01-01', '2023-01-05', '2023-01-09'):
        elo.play('atp', 'A', 'B', 'Hard', d(day))
    before = elo.mix_at('atp', 'A', 'Hard', d('2023-01-20'))
    after = elo.mix_at('atp', 'A', 'Hard', d('2023-07-09'))  # 181 Tage Pause
    assert before - after == pytest.approx(PAUSE_PARAMS.penalty * 181 / 365)
    elo.play('atp', 'B', 'D', 'Hard', d('2023-07-01'))  # B ist wieder aktiv, nur A kommt aus der Pause
    unpenalised = expected(elo.rating('atp', 'A', 'Hard')[2], elo.mix_at('atp', 'B', 'Hard', d('2023-07-09')))
    assert elo.prob_at('atp', 'A', 'B', 'Hard', 3, d('2023-07-09')) < unpenalised - 0.01
    elo.play('atp', 'B', 'A', 'Hard', d('2023-07-09'))
    assert elo.boost[('atp', 'A')] == PAUSE_PARAMS.boost_matches - 1


def test_tune_pause_runs_on_old_data_only():
    from src.activity import tune_pause
    raw = synthetic_matches(years=(2018, 2019), per_month=10, n_players=10, seed=2)
    grid = {'penalty': (0.0, 50.0), 'k_boost': (0.0,), 'boost_matches': (5,)}
    result = tune_pause(raw, 2019, 2019, grid, log=lambda *a: None)
    assert len(result) == 2 and result['log_loss'].between(0.3, 1.5).all()
    with pytest.raises(AssertionError):
        tune_pause(raw, 2018, 2018, grid, log=lambda *a: None)


def test_activity_on_slim_matches():
    """Backtest und Runner laden mit MODEL_COLUMNS (#80): Status und Spielstand für W/O und Aufgaben bleiben da."""
    from src.evaluation.predictors import MODEL_COLUMNS
    from src.models.gbdt import gbdt_table
    raw = _seq([('20230101', 'A', 'B', 'completed'), ('20230105', 'C', 'A', 'W/O'),
                ('20230110', 'B', 'A', 'RET'), ('20230120', 'A', 'C', 'completed')])
    slim = prepare_matches(raw, columns=MODEL_COLUMNS)
    t = gbdt_table(slim, groups=('activity', 'elop'))
    last = t.iloc[-1]
    s = _side(last, 'A')
    assert last[f'wo_days_{s}'] == 15 and last[f'retire_365_{s}'] == 1 and last[f'act_30d_{s}'] == 2
    assert t['elop_prob_a'].between(0, 1).all()


# ------------------------------------------------------------------ Kontext (src/context.py, #51)

def test_tourney_category():
    from src.context import category_bucket, round_ord, tourney_category
    assert tourney_category('main', 'G') == (8.0, pytest.approx(np.nan, nan_ok=True))
    assert tourney_category('main', 'PM')[0] == tourney_category('main', 'M')[0] == 6.0
    assert tourney_category('main', 'A')[0] > tourney_category('main', 'I')[0] > tourney_category('main', 'D')[0]
    assert tourney_category('itf', '25') == (1.0, 25.0)
    assert tourney_category('itf', 'ITF', 'M15 Lakewood, CA') == (1.0, 15.0)
    assert tourney_category('main', '50+H', 'W50+H Leipzig') == (1.0, 50.0)  # ITF-Turnier mit level main
    assert tourney_category('challenger', 'C', 'Bergamo 125') == (2.0, 125.0)
    assert np.isnan(tourney_category('challenger', 'C', 'Bergamo')[1])
    assert np.isnan(tourney_category('main', 'X')[0])
    assert [category_bucket(c) for c in (8.0, 7.0, 4.5, 2.0, 1.0)] == ['slam', 'top', 'main', 'chal', 'itf']
    assert round_ord('R128') == 10 and round_ord('q2') == 2 and np.isnan(round_ord(None)) and np.isnan(round_ord('?'))


def _tourney_rows():
    """Ein 64er-Feld mit Qualifikation: Q kommt durch die Quali bis ins Achtelfinale, dazu ein Turnier ohne Runden."""
    base = dict(tourney_id='t1', tourney_name='Open', surface='Hard', tourney_date='20240101', score='6-4 6-4',
                status='completed', tour='atp', level='main', tourney_level='A', best_of=3, winner_rank=50,
                loser_rank=60)
    rows = [
        dict(round='Q1', winner_name='Q', loser_name='X1', winner_entry='', loser_entry=''),
        dict(round='Q2', winner_name='Q', loser_name='X2'),
        dict(round='R64', winner_name='Q', loser_name='S', winner_entry='Q', winner_seed=np.nan, loser_seed=3,
             winner_rank_points=400.0, loser_rank_points=2000.0, draw_size=64),
        dict(round='R32', winner_name='Q', loser_name='X3', winner_entry='Q'),
        dict(round='R16', winner_name='Y', loser_name='Q', loser_entry='Q'),
    ]
    out = [{**base, 'match_num': i, 'match_date': '', **r} for i, r in enumerate(rows)]
    # Nächste Woche, Markt-Quelle ohne Runde
    out.append({**base, 'tourney_id': 'kalshi-Next', 'tourney_date': '20240108', 'match_num': 0, 'match_date': '',
                'round': np.nan, 'winner_name': 'Q', 'loser_name': 'X4'})
    return pd.DataFrame(out)


def test_context_values():
    m = prepare_matches(_tourney_rows())
    t = feature_table(m, groups=('context', 'entry'))
    t['round'] = m['round'].to_numpy()
    by_round = {r: row for r, row in zip(t['round'].fillna('none'), t.to_dict('records'))}
    q1, r64, r32, r16, nxt = (by_round[r] for r in ('Q1', 'R64', 'R32', 'R16', 'none'))
    assert q1['round_ord'] == 1 and r64['round_ord'] == 20 and np.isnan(nxt['round_ord'])
    assert all(r['tourney_cat'] == 4.5 for r in (q1, r64, nxt))
    # Feldgröße: in der Quali noch unbekannt, ab R64 aus der frühesten Hauptfeld-Runde
    assert np.isnan(q1['draw_log2']) and r64['draw_log2'] == 6 and r16['draw_log2'] == 6
    s = _side(q1, 'Q')
    assert q1[f'tm_matches_{s}'] == 0
    s = _side(r64, 'Q')
    assert (r64[f'tm_matches_{s}'], r64[f'tm_quali_{s}']) == (2, 2)
    assert r64[f"tm_matches_{'b' if s == 'a' else 'a'}"] == 0  # der Gesetzte startet erst
    s = _side(r16, 'Q')
    assert (r16[f'tm_matches_{s}'], r16[f'tm_quali_{s}']) == (4, 2)
    s = _side(nxt, 'Q')
    assert nxt[f'tm_matches_{s}'] == 0 and nxt[f'cat_n_{s}'] == 5  # neues Turnier, gleiche Kategorie
    # Entry: aus winner_*/loser_* auf A/B gedreht
    s, o = _side(r64, 'Q'), 'b' if _side(r64, 'Q') == 'a' else 'a'
    assert r64[f'entry_q_{s}'] == 1 and r64[f'entry_q_{o}'] == 0
    assert np.isnan(r64[f'seed_{s}']) and r64[f'seed_{o}'] == 3 and r64[f'seeded_{o}'] == 1
    assert r64[f'log_pts_{s}'] == pytest.approx(np.log1p(400)) and r64['draw_size_log2'] == 6
    assert r64['log_pts_diff'] == pytest.approx(r64['log_pts_a'] - r64['log_pts_b'])


def test_context_residuals_and_best_of_5():
    """Residuum je Kategorie: Ergebnis minus Elo2-Erwartung, nur aus früheren Matches, Best-of-5 getrennt."""
    rows = _tourney_rows()
    rows['best_of'] = 5
    m = prepare_matches(rows)
    t = feature_table(m, groups=('context',))
    last = t.iloc[-1]
    s = _side(last, 'Q')
    # Q hat 4 von 5 Matches gewonnen, Elo2 erwartet anfangs 0,5: Residuum positiv, geteilt durch n + RES_PRIOR
    from src.context import RES_PRIOR
    rec = m.iloc[:-1]
    res = sum((1.0 if (r['player_a'] == 'Q') == (r['label'] == 1) else 0.0)
              - (r['elo2_prob_a'] if r['player_a'] == 'Q' else 1 - r['elo2_prob_a']) for _, r in rec.iterrows())
    assert last[f'cat_res_{s}'] == pytest.approx(res / (5 + RES_PRIOR))
    assert last[f'bo5_res_{s}'] == pytest.approx(res / (5 + RES_PRIOR)) and last[f'bo5_n_{s}'] == 5
    first = t.iloc[0]
    assert first['cat_n_a'] == 0 and first['cat_res_a'] == 0 and first['bo5_n_a'] == 0


def test_context_missing_round_live(raw_stats):
    """
    Live ohne Runde (Markt-Quellen): FeatureBuilder.row für dasselbe Match mit und ohne Runde unterscheidet sich nur in
    der Runde, und ein mit 'context' trainiertes Modell sagt in beiden Fällen etwas Endliches voraus (#51, Akzeptanz).
    """
    pytest.importorskip('lightgbm')
    from src.models.gbdt import FEATURES, GBDTParams, fit_on_history, gbdt_table
    m = prepare_matches(raw_stats)
    features = FEATURES + group_columns(('context',))
    table = gbdt_table(m, groups=('context',))
    model = fit_on_history(table[features], table['label'], table['date'],
                           GBDTParams(max_rounds=50, min_data_in_leaf=20), val_months=3, features=features)
    builder = FeatureBuilder(('context',))
    records = m.to_dict('records')
    for rec in records[:-1]:
        builder.update(rec)
    last = dict(records[-1], round='QF')
    with_round, without = builder.row(last), builder.row({**last, 'round': np.nan})
    assert with_round['round_ord'] == 50 and np.isnan(without['round_ord'])
    for c in group_columns(('context',)):
        if c not in ('round_ord', 'draw_log2'):
            assert with_round[c] == pytest.approx(without[c], nan_ok=True), c
    X = table[features].iloc[[-1]].assign(round_ord=50.0)
    p = model.predict(pd.concat([X, X.assign(round_ord=np.nan)], ignore_index=True))
    assert np.isfinite(p).all() and ((p > 0) & (p < 1)).all()


def test_all_groups_together_on_slim_matches(raw_stats):
    """Kombination M2: alle Gruppen in einem Lauf, keine doppelten Spalten, Werte wie bei den Gruppen einzeln."""
    from src.evaluation.predictors import MODEL_COLUMNS
    from src.feature_groups import GROUP_PLAYER_FEATURES
    from src.models.gbdt import gbdt_table
    groups = tuple(GROUP_PLAYER_FEATURES)
    m = prepare_matches(raw_stats, columns=MODEL_COLUMNS)
    together = gbdt_table(m, groups=groups)
    assert together.columns.is_unique
    for g in ('activity', 'context', 'speed', 'venue'):
        alone = gbdt_table(m, groups=(g,))
        cols = group_columns((g,))
        pd.testing.assert_frame_equal(together[cols], alone[cols], check_dtype=False)


# ------------------------------------------------------------------ Matches ohne Spielstand (#42)

def _play(builder, day, score, won=True, minutes=None, best_of=3, tour='atp'):
    """Ein Match von X gegen einen neuen Gegner."""
    builder.update({'tour': tour, 'player_a': 'X', 'player_b': f'G{day}', 'label': int(won), 'surface': 'Hard',
                    'date': pd.Timestamp('2020-01-01') + pd.Timedelta(days=day), 'score': score, 'minutes': minutes,
                    'best_of': best_of, 'status': 'completed'})


def _state(builder, day, tour='atp'):
    row = builder.row({'tour': tour, 'player_a': 'X', 'player_b': 'Z', 'label': 1, 'surface': 'Hard',
                       'date': pd.Timestamp('2020-01-01') + pd.Timedelta(days=day)})
    return {k[:-2]: v for k, v in row.items() if k.endswith('_a')}


@pytest.mark.parametrize('won', [True, False])
def test_missing_score_half(won):
    """gaps='half' ist das Verhalten vor #42 und die Basis aller Vergleiche: 0,5, kein Tiebreak, keine Müdigkeit."""
    builder = FeatureBuilder(gaps='half')
    _play(builder, 0, None, won=won)
    s = _state(builder, 1)
    assert (s['game_share'], s['set_share'], s['tiebreak_rate']) == (0.5, 0.5, 0)
    assert (s['fatigue_matches_7d'], s['fatigue_sets_7d'], s['fatigue_minutes_7d']) == (1, 0, 0)
    _play(builder, 1, None, won=won, minutes=71)
    s = _state(builder, 2)
    assert (s['fatigue_sets_7d'], s['fatigue_minutes_7d']) == (0, 71)


def test_default_gaps_per_tour(monkeypatch):
    """Ein Stand für beide Touren (wie live) nimmt die Art der Tour, eine ausdrücklich genannte gilt für alle."""
    from src import feature_groups
    monkeypatch.setattr(feature_groups, 'DEFAULT_GAPS', {'atp': 'typical', 'wta': 'nan'})
    shares = {}
    for gaps in (None, 'half'):
        builder = FeatureBuilder(gaps=gaps)
        for tour in ('atp', 'wta'):
            _play(builder, 0, None, tour=tour)
            shares[gaps, tour] = _state(builder, 1, tour=tour)['game_share']
    assert shares[None, 'atp'] == TYPICAL_MATCHES['atp', 3].game_share and np.isnan(shares[None, 'wta'])
    assert shares['half', 'atp'] == shares['half', 'wta'] == 0.5
    with pytest.raises(ValueError, match='itf'):
        feature_groups.default_gaps('itf')


@pytest.mark.parametrize('missing', [None, np.nan, ''])
def test_missing_score_is_unknown_not_half(missing):
    """gaps='nan': Ein Match ohne Spielstand ändert die Mittelwerte nicht, zählt aber als gespielt."""
    builder = FeatureBuilder(('known',), gaps='nan')
    _play(builder, 0, '6-2 7-6(3)')
    before = _state(builder, 1)
    assert before['game_share'] == pytest.approx(13 / 21) and before['tiebreak_rate'] == 0.5
    assert before['score_known_rate'] == 1
    _play(builder, 1, missing, won=False)
    after = _state(builder, 2)
    for f in ('game_share', 'set_share', 'tiebreak_rate'):
        assert after[f] == before[f], f
    assert after['win_rate'] == 0.5 and after['n_matches'] == 2 and after['score_known_rate'] == 0.5
    # nur Matches ohne Spielstand: unbekannt statt 0,5
    builder = FeatureBuilder(('known',), gaps='nan')
    _play(builder, 0, missing)
    only = _state(builder, 1)
    assert np.isnan([only['game_share'], only['set_share'], only['tiebreak_rate']]).all()
    assert only['score_known_rate'] == 0 and only['win_rate'] == 1
    # der Gegner (player_b) ebenso, und nach zehn weiteren Matches ist die Lücke aus dem Fenster
    assert builder.extra.values('atp', 'Z', 'G0', pd.Timestamp('2020-01-02'), 'Hard', 3)[1] == 0
    for day in range(1, 11):
        _play(builder, day, '6-2 6-2')
        assert _state(builder, day + 1)['score_known_rate'] == pytest.approx(1 if day == 10 else day / (day + 1))


def test_missing_score_typical_values():
    """gaps='typical': typische Anteile für Sieger und Verlierer statt 0,5."""
    typical = TYPICAL_MATCHES['wta', 3]
    builder = FeatureBuilder(gaps='typical')
    _play(builder, 0, None, tour='wta')
    s = _state(builder, 1, tour='wta')
    assert (s['game_share'], s['set_share'], s['tiebreak_rate']) == pytest.approx(
        (typical.game_share, typical.set_share, typical.tiebreak_rate))
    _play(builder, 1, None, won=False, tour='wta')
    s = _state(builder, 2, tour='wta')
    assert (s['game_share'], s['set_share']) == pytest.approx((0.5, 0.5))  # ein Sieg, eine Niederlage
    assert all(0.5 < t.game_share < t.set_share < 1 for t in TYPICAL_MATCHES.values())


@pytest.mark.parametrize('won', [True, False])
@pytest.mark.parametrize('gaps', ['nan', 'typical'])
def test_missing_score_fatigue(gaps, won):
    """Müdigkeit ohne Spielstand: typische Sätze und Minuten je Tour und Best-of, eine bekannte Spielzeit geht vor."""
    for tour, best_of in TYPICAL_MATCHES:
        builder = FeatureBuilder(gaps=gaps)
        _play(builder, 0, None, won=won, best_of=best_of, tour=tour)
        s = _state(builder, 1, tour=tour)
        typical = TYPICAL_MATCHES[tour, best_of]
        assert (s['fatigue_matches_7d'], s['fatigue_sets_7d'], s['fatigue_minutes_7d']) == (
            1, typical.sets, typical.minutes)
    builder = FeatureBuilder(gaps=gaps)
    _play(builder, 0, None, won=won, minutes=71)
    _play(builder, 1, '6-0 6-0')  # Spielstand ohne Spielzeit: weiter aus den Games geschätzt
    assert _state(builder, 2)['fatigue_minutes_7d'] == pytest.approx(71 + 12 * MINUTES_PER_GAME)


def test_score_gaps_only_touch_missing_scores(raw):
    """Mit allen Spielständen liefern alle Arten dieselbe Tabelle, ohne unterscheiden sie sich."""
    def tables(df):
        m = prepare_matches(df)
        return {g: _values(feature_table(m, FeatureBuilder(gaps=g))) for g in SCORE_GAPS}

    full = tables(raw)
    missing = tables(raw.assign(score=raw['score'].where(raw.index % 3 != 0, np.nan)))
    for g in ('nan', 'typical'):
        pd.testing.assert_frame_equal(full[g], full['half'])
        assert not missing[g].equals(missing['half'])
    with pytest.raises(ValueError, match='gaps'):
        FeatureBuilder(gaps='raten')


@pytest.mark.parametrize('gaps', SCORE_GAPS)
def test_score_gaps_do_not_look_ahead(raw, gaps):
    """Abschneiden (kein Blick in die Zukunft) auch mit fehlenden Spielständen, samt score_known_rate."""
    holes = raw.assign(score=raw['score'].where(raw.index % 3 != 0, np.nan))

    def table(df):
        m = prepare_matches(df)
        return _values(feature_table(m, FeatureBuilder(('known',), gaps=gaps)).set_index('match_id'))

    full, early = table(holes), table(holes[holes['match_date'] < '20200615'])
    pd.testing.assert_frame_equal(full.loc[early.index], early)
    # Der eigene Spielstand steht nicht in der Zeile des Matches
    last = prepare_matches(holes)['match_id'].iloc[-1]
    own = holes.copy()
    order = prepare_matches(holes)
    sel = (own['tourney_id'] == order['tourney_id'].iloc[-1]) & (own['match_num'] == order['match_num'].iloc[-1])
    own.loc[sel, 'score'] = '6-0 6-0'
    pd.testing.assert_series_equal(table(own).loc[last], full.loc[last])


# ------------------------------------------------------------------ Markt-Rating erst ab Veröffentlichung (#49)

def _market_rows(rows):
    """Erfundene Matches (Turnier, Turnierstart, Matchtag, Sieger, Verlierer, Quote Sieger, Quote Verlierer)."""
    return pd.DataFrame([dict(tourney_id=t, tourney_name=t, surface='Hard', tourney_level=level, tourney_date=start,
                              match_date=day, match_num=i, round='R32', winner_name=w, loser_name=l, winner_rank=10,
                              loser_rank=20, tour='atp', level='main', score='6-4 6-4', status='completed', PSW=ow, PSL=ol)
                         for i, (t, level, start, day, w, l, ow, ol) in enumerate(rows)])


def _market_table(raw):
    m = prepare_matches(raw)
    t = feature_table(m, groups=('market', 'marketlag'))
    t['day'] = m['date'].dt.strftime('%Y%m%d').to_numpy()
    return m, t


def test_market_release_is_monday_after_tournament():
    m = prepare_matches(_market_rows([
        ('T1', 'A', '20230102', '20230102', 'A', 'B', 1.5, 2.6),
        ('T1', 'A', '20230102', '20230108', 'A', 'C', 1.5, 2.6),   # Finale am Sonntag
        ('T2', 'A', '20230109', '20230116', 'A', 'B', 1.5, 2.6),   # Finale am Montag: erst eine Woche später
        ('G1', 'G', '20230227', '20230228', 'A', 'B', 1.5, 2.6),   # Slam: nie vor dem Ende der zweiten Woche
        ('T3', 'A', '20230403', '20230403', 'A', 'B', np.nan, np.nan)])).set_index('tourney_id')
    assert set(m.loc['T1', 'market_from']) == {pd.Timestamp('2023-01-09')}
    assert m.loc['T2', 'market_from'] == pd.Timestamp('2023-01-23')
    assert m.loc['G1', 'market_from'] == pd.Timestamp('2023-03-13')
    assert pd.isna(m.loc['T3', 'market_from'])


def test_marketlag_waits_for_publication():
    raw = _market_rows([
        ('T1', 'A', '20230102', '20230102', 'A', 'B', 1.5, 2.6),
        ('T1', 'A', '20230102', '20230104', 'A', 'B', 1.5, 2.6),   # im selben Turnier: Preis noch nicht bekannt
        ('T1', 'A', '20230102', '20230108', 'C', 'D', 1.5, 2.6),
        ('T2', 'A', '20230108', '20230108', 'A', 'B', 1.5, 2.6),   # Sonntag vor der Veröffentlichung
        ('T3', 'A', '20230109', '20230109', 'A', 'B', 1.5, 2.6)])  # Montag: jetzt bekannt
    _, t = _market_table(raw)
    counts = t[t['player_a'].isin(['A', 'B'])].sort_values('day')
    assert counts['mkt_n_a'].tolist() == [0, 1, 2, 3]
    assert counts['mkl_n_a'].tolist() == [0, 0, 0, 3]
    last = counts.iloc[-1]
    assert np.isnan(counts.iloc[2]['mkl_prob_a']) and last['mkl_days_a'] == 1
    assert (last['mkl_prob_a'] > 0.5) == (last['player_a'] == 'A')


def test_marketlag_ignores_unpublished_price():
    """Ein anderer Preis im laufenden Turnier ändert marketlag bis zur Veröffentlichung nicht, market schon."""
    rows = [('T1', 'A', '20230102', '20230102', 'A', 'B', 1.5, 2.6),
            ('T1', 'A', '20230102', '20230105', 'A', 'B', 1.5, 2.6),
            ('T2', 'A', '20230109', '20230109', 'A', 'B', 1.5, 2.6)]
    changed = [rows[0][:6] + (4.0, 1.25)] + rows[1:]
    (_, a), (_, b) = _market_table(_market_rows(rows)), _market_table(_market_rows(changed))
    a, b = a.sort_values('day').reset_index(drop=True), b.sort_values('day').reset_index(drop=True)
    assert a.loc[1, 'mkl_prob_a'] == pytest.approx(b.loc[1, 'mkl_prob_a'], nan_ok=True)
    assert a.loc[1, 'mkt_prob_a'] != pytest.approx(b.loc[1, 'mkt_prob_a'])
    assert a.loc[2, 'mkl_prob_a'] != pytest.approx(b.loc[2, 'mkl_prob_a'])
