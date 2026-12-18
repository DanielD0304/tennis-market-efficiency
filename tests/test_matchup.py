"""
Matchup-Gruppen speed, lefty und venue (src/matchup.py, #54): dieselben Leakage-Tests wie für die Gruppen aus #47
(Abschneiden, Ergebnis/Stats/Elo des Matches, Live-Zeile gleich Tabellenzeile), dazu Turnier-Schlüssel und Austragungen.
Nur erfundene Matches.
"""
import pickle

import numpy as np
import pandas as pd
import pytest

from src.evaluation.predictors import MODEL_COLUMNS, prepare_matches
from src.feature_groups import GROUP_PLAYER_FEATURES, group_columns, normalize_groups
from src.features import KEY_COLUMNS, FeatureBuilder, feature_table
from src.matchup import MATCHUP_PLAYER_FEATURES, MATCHUP_SHARED_FEATURES, tourney_key
from tests.test_evaluation import synthetic_matches
from tests.test_features import STAT_PAIRS

MU = tuple(MATCHUP_PLAYER_FEATURES)
NAMES = ['Cincinnati Masters', 'ATP Cincinnati', 'Basel', 'Paris Masters', 'Open 3']


@pytest.fixture(scope="module")
def raw_mu():
    df = synthetic_matches(years=(2020, 2021), per_month=15, n_players=12, seed=5)
    rng = np.random.default_rng(2)
    n = len(df)
    df['score'] = np.where(df['status'] == 'W/O', 'W/O', np.where(df['status'] == 'RET', '6-4 2-1 RET', '6-3 4-6 7-5'))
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
    df.loc[df.index % 7 == 0, [c for pair in STAT_PAIRS for c in pair]] = np.nan
    # Turniername je Monat (ein Monat = eine Austragung), Halle je Turnier, Hand je Spieler
    month = df['tourney_date'].str[4:6].astype(int)
    df['tourney_name'] = [NAMES[m % len(NAMES)] for m in month]
    df['court'] = np.where(df['tourney_name'].isin(['Basel', 'Paris Masters']), 'Indoor', 'Outdoor')
    df['tourney_ioc'] = 'USA'
    hands = {f"Player {i:02d}": ('L' if i % 3 == 0 else 'U' if i == 5 else 'R') for i in range(12)}
    df['winner_hand'] = df['winner_name'].map(hands)
    df['loser_hand'] = df['loser_name'].map(hands)
    return df


def _table(df, groups=MU, columns=None):
    return feature_table(prepare_matches(df, columns=columns), groups=groups).set_index('match_id')


def _values(t):
    return t.drop(columns=[c for c in KEY_COLUMNS if c in t.columns]).astype(float)


def test_tourney_key():
    assert tourney_key('Cincinnati Masters') == tourney_key('ATP Cincinnati') == 'cincinnati'
    assert tourney_key("'s-Hertogenbosch") == tourney_key('ATP S-Hertogenbosch') == 'shertogenbosch'
    assert tourney_key('Winston-Salem') == tourney_key('ATP Winston Salem') == 'winstonsalem'
    assert tourney_key('Adelaide 1') == tourney_key('Adelaide 2') == 'adelaide'
    assert tourney_key('Australian Open') == tourney_key('Australian Open Women Singles') == 'australian'
    assert tourney_key('French Open') == tourney_key('Roland Garros') == 'rolandgarros'
    assert tourney_key('Davis Cup Finals QF: ARG vs GER') == tourney_key('Davis Cup Finals RR: ITA vs NED')
    assert tourney_key('W50+H Pazardzhik') == 'pazardzhik'
    assert tourney_key('Open 3', 'GER') == 'ioc:GER' and tourney_key('Open 3') == ''
    assert tourney_key(float('nan')) == ''


def test_groups_and_alias():
    assert normalize_groups(['matchup']) == MU
    assert normalize_groups(['venue', 'serve', 'matchup']) == ('serve',) + MU
    from src.models.gbdt import parse_variant
    assert parse_variant('gbdt.matchup')[0] == MU
    assert parse_variant('gbdt.serve.speed')[0] == ('serve', 'speed')
    cols = group_columns(['speed'])
    assert cols[:3] == MATCHUP_SHARED_FEATURES['speed'] and 'court_ace_x_diff' in cols
    assert not any(c.endswith('_a') for c in MATCHUP_SHARED_FEATURES['speed'])  # swap lässt sie stehen


def test_matchup_truncation_does_not_change_features(raw_mu):
    full = _table(raw_mu)
    early = _table(raw_mu[raw_mu['match_date'] < '20210515'])
    pd.testing.assert_frame_equal(_values(full.loc[early.index]), _values(early))


def test_matchup_outcome_stats_and_elo_do_not_leak(raw_mu):
    order = prepare_matches(raw_mu)
    k = len(order) // 2
    later = set(zip(order.loc[k:, 'tourney_id'], order.loc[k:, 'match_num']))
    sel = np.array([(t, n) in later for t, n in zip(raw_mu['tourney_id'], raw_mu['match_num'])])
    # Ab Match k: Sieger <-> Verlierer samt Hand, Stats und Quoten, dazu andere Stats und ein anderer Spielstand
    changed = raw_mu.copy()
    for w, l in [('winner_name', 'loser_name'), ('winner_rank', 'loser_rank'), ('winner_hand', 'loser_hand'),
                 ('PSW', 'PSL'), ('B365W', 'B365L'), ('AvgW', 'AvgL')] + STAT_PAIRS:
        changed.loc[sel, [w, l]] = raw_mu.loc[sel, [l, w]].to_numpy()
    changed.loc[sel, 'w_ace'] = changed.loc[sel, 'w_ace'] * 3
    changed.loc[sel & (changed['status'] == 'completed'), 'score'] = '6-0 6-0'

    def by_match(df):
        m = prepare_matches(df)
        t = feature_table(m, groups=MU)
        return {(tid, num): row for tid, num, row in zip(m['tourney_id'], m['match_num'], t.to_dict('records'))}

    a, b = by_match(raw_mu), by_match(changed)
    player = [f for g in MU for f in GROUP_PLAYER_FEATURES[g]]
    shared = [c for g in MU for c in MATCHUP_SHARED_FEATURES.get(g, [])]
    keys = list(zip(order['tourney_id'], order['match_num']))
    for key in keys[:k + 1]:
        mine, other = a[key], b[key]
        same = mine['player_a'] == other['player_a']
        for f in player:
            expected = mine[f'{f}_a'] if same else mine[f'{f}_b']
            assert other[f'{f}_a'] == pytest.approx(expected, nan_ok=True, abs=1e-9), (key, f)
        for c in shared:
            assert other[c] == pytest.approx(mine[c], nan_ok=True, abs=1e-9), (key, c)
    # Gegenprobe: am Ende unterscheiden sich die Werte (sonst prüft der Test nichts)
    late = keys[-1]
    assert any(a[late][c] != pytest.approx(b[late][c], nan_ok=True, abs=1e-9)
               for c in ('court_ace', 'lefty_res_a', 'lefty_res_b', 'tourney_res_a', 'tourney_res_b'))


def test_builder_row_matches_table(raw_mu):
    """FeatureBuilder.row (Live-Pfad) liefert dieselben Matchup-Werte wie die Tabelle."""
    m = prepare_matches(raw_mu)
    table = feature_table(m, groups=MU)
    builder = FeatureBuilder(MU)
    records = m.to_dict('records')
    for rec in records[:-1]:
        builder.update(rec)
    row = builder.row(records[-1])
    for c in group_columns(MU):
        assert row[c] == pytest.approx(table.iloc[-1][c], nan_ok=True, abs=1e-12), c
    pickle.loads(pickle.dumps(builder))  # Stand bleibt picklebar (Cache in predict.py)


def test_matchup_values_on_slim_matches(raw_mu):
    """Mit MODEL_COLUMNS (#80) bleiben Turniername, Halle, Hand und Stats erhalten; die Basis bleibt unverändert."""
    slim = _table(raw_mu, columns=MODEL_COLUMNS)
    pd.testing.assert_frame_equal(slim, _table(raw_mu))
    base = feature_table(prepare_matches(raw_mu, columns=MODEL_COLUMNS)).set_index('match_id')
    pd.testing.assert_frame_equal(slim[base.columns], base)
    t = slim.sort_values('date')
    for c in ('court_ace', 'court_spw', 'ace_dep_a', 'serve_dep_a', 'court_ace_x_a', 'lefty_res_a', 'hand_res_a',
              'tourney_res_a', 'indoor_res_a', 'cond_res_a'):
        assert t[c].notna().any(), c
    first = t.iloc[0]
    assert first['court_n'] == 0 and np.isnan(first['court_ace']) and first['lefty_n_a'] == 0
    assert first['tourney_n_a'] == 0 and np.isnan(first['tourney_res_a'])
    assert t['court_ace'].abs().max() < 0.2 and t['court_spw'].abs().max() < 0.3
    assert t[['lefty_res_a', 'tourney_res_a', 'indoor_res_a']].abs().max().max() < 1
    # Bei einem linkshändigen Gegner ist hand_res die Bilanz gegen Linkshänder
    m = prepare_matches(raw_mu).set_index('match_id')
    hand_b = np.where(m['label'] == 1, m['loser_hand'], m['winner_hand'])
    lefty = pd.Series(hand_b == 'L', index=m.index).loc[t.index]
    np.testing.assert_allclose(t.loc[lefty, 'hand_res_a'], t.loc[lefty, 'lefty_res_a'])
    unknown = pd.Series(hand_b == 'U', index=m.index).loc[t.index]
    assert t.loc[unknown, 'hand_res_a'].isna().all()


def _match(day, tourney, winner, loser, rnd='R32', num=0, court='Outdoor'):
    return dict(tourney_id=f'{tourney}-{day[:4]}', tourney_name=tourney, surface='Hard', tourney_date=day,
                match_date=day, match_num=num, round=rnd, winner_name=winner, loser_name=loser, winner_rank=50,
                loser_rank=10, score='6-4 6-4', status='completed', court=court, tour='atp',
                winner_hand='R', loser_hand='R')


def test_venue_counts_only_earlier_editions():
    """
    Turnier-Historie: frühere Rundenmatches derselben Austragung zählen nicht (#73: Sackmann hat nur den Turnierstart),
    frühere Austragungen schon, auch unter anderem Namen derselben Quelle-Variante ('ATP Cincinnati').
    """
    raw = pd.DataFrame([
        _match('20220815', 'Cincinnati Masters', 'A', 'B', num=1),
        _match('20230814', 'ATP Cincinnati', 'A', 'C', num=1),
        _match('20230814', 'ATP Cincinnati', 'A', 'D', rnd='R16', num=2),
        _match('20231030', 'Basel', 'A', 'E', num=1, court='Indoor'),
    ])
    m = prepare_matches(raw)
    t = feature_table(m, groups=['venue'])
    t['round'] = m['round'].to_numpy()
    t['tourney'] = m['tourney_name'].to_numpy()

    def side(r):
        return 'a' if r['player_a'] == 'A' else 'b'

    r32 = t[(t['tourney'] == 'ATP Cincinnati') & (t['round'] == 'R32')].iloc[0]
    r16 = t[t['round'] == 'R16'].iloc[0]
    basel = t[t['tourney'] == 'Basel'].iloc[0]
    assert r32[f'tourney_n_{side(r32)}'] == 1 and r32[f'tourney_res_{side(r32)}'] > 0  # Sieg als Außenseiter 2022
    assert r16[f'tourney_n_{side(r16)}'] == 1                                         # R32 2023 zählt nicht
    assert basel[f'tourney_n_{side(basel)}'] == 0 and np.isnan(basel[f'indoor_res_{side(basel)}'])
    assert basel[f'cond_res_{side(basel)}'] == pytest.approx(basel[f'indoor_res_{side(basel)}'], nan_ok=True)


def _stat_match(day, num, winner, loser, rng):
    m = _match(day, 'Basel', winner, loser, num=num, court='Indoor')
    for side in ('w', 'l'):
        svpt = int(rng.integers(60, 100))
        first_in = int(svpt * 0.6)
        m.update({f'{side}_svpt': svpt, f'{side}_1stIn': first_in, f'{side}_1stWon': int(first_in * 0.7),
                  f'{side}_2ndWon': int((svpt - first_in) * 0.5), f'{side}_ace': int(rng.integers(0, 12)),
                  f'{side}_df': 2, f'{side}_bpFaced': 5, f'{side}_bpSaved': 3})
    return m


def test_speed_ignores_other_matches_of_the_same_day():
    """
    Court-Speed und Tour-Schnitt lesen nur Tage vor dem Match: Ein anderes Match desselben Tages, das in der
    Sortierung (Runde, match_num) zufällig vorher steht, ändert nichts. Ein Match vom Vortag schon (Gegenprobe).
    """
    rng = np.random.default_rng(7)
    players = [f'P{i}' for i in range(6)]
    rows = [_stat_match(f'202301{d:02d}', 1, players[d % 6], players[(d + 1) % 6], rng) for d in range(1, 29)]
    rows += [_stat_match('20230130', 1, 'P0', 'P1', rng), _stat_match('20230130', 2, 'P2', 'P3', rng)]
    raw = pd.DataFrame(rows)
    cols = ['court_ace', 'court_spw', 'court_n', 'ace_dep_a', 'ace_dep_b', 'serve_dep_a', 'serve_dep_b']

    def checked(df):
        m = prepare_matches(df)
        t = feature_table(m, groups=['speed'])
        r = t[(m['match_date'] == '20230130').to_numpy() & (m['match_num'] == 2).to_numpy()].iloc[0]
        assert {r['player_a'], r['player_b']} == {'P2', 'P3'}
        return pd.Series({c: r[c] for c in cols}), r

    base, r = checked(raw)
    # 28 Vortage mit je zwei Beobachtungen; am ersten Tag fehlt noch der Tour-Schnitt
    assert base['court_n'] == 54 and not np.isnan(base['court_ace'])

    same_day = raw.copy()
    same_day.loc[28, ['w_ace', 'l_ace', 'w_1stWon']] = [40, 40, 5]
    changed, r2 = checked(same_day)
    assert r2['player_a'] == r['player_a']
    pd.testing.assert_series_equal(changed, base)

    day_before = raw.copy()
    day_before.loc[27, ['w_ace', 'l_ace', 'w_1stWon']] = [40, 40, 5]
    assert checked(day_before)[0]['court_ace'] != pytest.approx(base['court_ace'])
