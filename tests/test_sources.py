"""Tests für Download-Auswertung, Zusammenführung und CSV-Rücklesen (ohne Netz)."""
import os
from collections import Counter

import pytest

from src.names import candidate_keys
from src.sources import build, espn, tuk
from src.sources.common import round_code, status_from_score
from src.sources.places import tourney_country


def _competitor(name, won, games, tiebreaks=None):
    tiebreaks = tiebreaks or {}
    return {
        'winner': won,
        'athlete': {'displayName': name},
        'linescores': [{'value': float(g), 'winner': w, **({'tiebreak': tiebreaks[i]} if i in tiebreaks else {})}
                       for i, (g, w) in enumerate(games)],
    }


def _comp(cid, rnd, status, a, b, date="2026-10-08T05:00Z"):
    return {'id': cid, 'date': date, 'round': {'displayName': rnd},
            'status': {'type': {'description': status}}, 'competitors': [a, b]}


SCOREBOARD = {'events': [
    {'id': '315-2026', 'name': 'Rolex Shanghai Masters', 'date': '2026-10-05T04:00Z',
     'venue': {'displayName': 'Shanghai, China PR'},
     'groupings': [
         {'grouping': {'displayName': "Men's Singles"}, 'competitions': [
             _comp('1', 'Qualifying 1st Round', 'Final',
                   _competitor('Q Winner', True, [(6, True), (6, True)]), _competitor('Q Loser', False, [(1, False), (1, False)])),
             _comp('2', 'Round 1', 'Final',
                   _competitor('Arthur Gea', True, [(6, True), (6, False), (7, True)], {1: 1}),
                   _competitor('Ugo Humbert', False, [(4, False), (7, True), (5, False)], {1: 7})),
             _comp('3', 'Round 2', 'Retired',
                   _competitor('Carlos Alcaraz', True, [(6, True), (2, False)]),
                   _competitor('Juan Manuel Cerundolo', False, [(3, False), (2, False)])),
             _comp('4', 'Round 2', 'Walkover',
                   _competitor('Jannik Sinner', True, []), _competitor('Ben Shelton', False, [])),
             _comp('5', 'Round 4', 'Scheduled',
                   _competitor('A', False, []), _competitor('B', False, [])),
             _comp('6', 'Quarterfinal', 'Scheduled',
                   _competitor('C', False, []), _competitor('D', False, [])),
         ]},
         {'grouping': {'displayName': "Women's Singles"}, 'competitions': [
             _comp('9', 'Round 1', 'Final', _competitor('X', True, [(6, True)]), _competitor('Y', False, [(0, False)])),
         ]},
     ]},
    {'id': '99', 'name': 'Laver Cup', 'groupings': []},
]}


def test_espn_parse():
    rows = {r['espn_id']: r for r in espn.parse(SCOREBOARD)}
    # Qualifikation, Damen, geplante Matches und Show-Events fliegen raus
    assert set(rows) == {'2', '3', '4'}

    r1 = rows['2']
    assert (r1['winner_name'], r1['loser_name']) == ('Arthur Gea', 'Ugo Humbert')
    assert r1['score'] == '6-4 6-7(1) 7-5'
    assert r1['round'] == 'R128'  # 4 Runden vor dem Viertelfinale
    assert (r1['tourney_date'], r1['match_date']) == ('20261005', '20261008')
    assert r1['location'] == 'Shanghai'

    assert rows['3']['round'] == 'R64'
    assert (rows['3']['status'], rows['3']['score']) == ('RET', '6-3 2-2 RET')
    assert (rows['4']['status'], rows['4']['score']) == ('W/O', 'W/O')


@pytest.mark.parametrize('fn, args, code', [
    (round_code, (1, 4), 'R128'), (round_code, (4, 4), 'R16'), (round_code, (1, 2), 'R32'),
    (tuk._round, ('2nd Round', 2), 'R16'), (tuk._round, ('The Final', 2), 'F'),
])
def test_round_codes(fn, args, code):
    assert fn(*args) == code


@pytest.mark.parametrize('score, status', [('6-4 3-1 RET', 'RET'), ('W/O', 'W/O'), ('6-4 6-4', 'completed')])
def test_status_from_score(score, status):
    assert status_from_score(score) == status


def test_candidate_keys():
    assert ('cerundolo', 'j') in candidate_keys('Juan Manuel Cerundolo')
    assert ('minaur', 'a') in candidate_keys('Alex de Minaur')
    assert candidate_keys('Cerundolo J.M.') == [('cerundolo', 'j')]


def _row(source, w, l, tourney_date, match_date=None, **kw):
    return {'source': source, 'winner_name': w, 'loser_name': l, 'tourney_date': tourney_date,
            'match_date': match_date or tourney_date, 'match_num': kw.pop('match_num', 0), **kw}


def test_build_merges_and_dedupes():
    sackmann = [
        _row('sackmann', 'Carlos Alcaraz', 'Juan Manuel Cerundolo', '20260525', surface='Clay',
             tourney_name='Roland Garros', winner_rank=2, loser_rank=60, w_svpt=80),
        _row('sackmann', 'Felix Auger Aliassime', 'Daniil Medvedev', '20260511', surface='Clay',
             tourney_name='Rome Masters', winner_rank=25, loser_rank=9),
    ]
    tuk_rows = [
        # Dasselbe RG-Match (spätes Matchdatum) -> Duplikat, liefert aber Quoten (vertauschte Reihenfolge)
        _row('tuk', 'Cerundolo J.M.', 'Alcaraz C.', '20260525', '20260605',
             B365W=5.0, B365L=1.2, PSW=5.5, PSL=1.18, AvgW=5.0, AvgL=1.2, MaxW=5.8, MaxL=1.22,
             BFEW=5.9, BFEL=1.21, location='Paris'),
        # Neues Match nach dem Sackmann-Ende
        _row('tuk', 'Alcaraz C.', 'Medvedev D.', '20261001', '20261005', surface='Hard',
             tourney_name='China Open', winner_rank=1, loser_rank=12, B365W=1.3, B365L=3.5,
             location='Beijing'),
        _row('tuk', 'Medvedev D.', 'Gea A.', '20260920', '20260922', surface='Hard',
             tourney_name='Shanghai Masters', winner_rank=11, loser_rank=70, location='Shanghai'),
    ]
    espn_rows = [
        # Gleiches Match wie bei tennis-data (anderes Datum durch Zeitzone) -> Duplikat
        _row('espn', 'Carlos Alcaraz', 'Daniil Medvedev', '20260930', '20261006', tourney_name='China Open'),
        # Laufendes Turnier, gibt es nur bei ESPN; Schreibweise mit Bindestrich und Akzent
        _row('espn', 'Félix Auger-Aliassime', 'Arthur Gea', '20261005', '20261008',
             tourney_name='Rolex Shanghai Masters', location='Shanghai'),
    ]

    rows, stats = build.build(sackmann, tuk_rows, espn_rows)

    assert stats['sackmann'] == 2
    assert stats['tuk'] == 2
    assert stats['espn'] == 1
    assert stats['duplicates'] == 2

    names = {r['winner_name'] for r in rows} | {r['loser_name'] for r in rows}
    # Alle Schreibweisen auf einen Namen pro Spieler
    assert names == {'Carlos Alcaraz', 'Juan Manuel Cerundolo', 'Felix Auger Aliassime', 'Daniil Medvedev', 'Arthur Gea'}

    rg = next(r for r in rows if r['source'] == 'sackmann' and r['winner_name'] == 'Carlos Alcaraz')
    # Quoten getauscht, weil tennis-data das Match andersherum führt
    assert (rg['B365W'], rg['B365L'], rg['PSW'], rg['PSL']) == (1.2, 5.0, 1.18, 5.5)
    assert (rg['BFEW'], rg['BFEL'], rg['MaxW'], rg['MaxL']) == (1.21, 5.9, 1.22, 5.8)

    sh = next(r for r in rows if r['source'] == 'espn')
    assert sh['surface'] == 'Hard'  # über 'shanghai' im Turniernamen
    assert sh['winner_rank'] == 25  # letztes bekanntes Ranking
    assert sh['loser_rank'] == 70

    # chronologisch sortiert
    assert [r['tourney_date'] for r in rows] == sorted(r['tourney_date'] for r in rows)


def test_rank_lookup_never_looks_ahead():
    rank = build._rank_lookup([
        _row('tml', 'Bea Beta', 'Ann Alpha', '20260801', winner_rank='210', loser_rank=150),
        _row('tml', 'Ann Alpha', 'Bea Beta', '20260601', '20260603', winner_rank=300, loser_rank=None),
    ])
    assert rank('Ann Alpha', '20260602') is None       # erster Rang erst am Tag danach
    assert rank('Ann Alpha', '20260603') == 300        # Rangliste vom Turnierstart, am Matchtag bekannt
    assert rank('Ann Alpha', '20260731') == 300
    assert rank('Ann Alpha', '20260802') == 150
    assert rank('Bea Beta', '20260731') is None        # vorher nur eine Zeile ohne Rang
    assert rank('Cid Gamma', '20260802') is None


def test_build_takes_ranks_only_from_earlier_matches():
    """
    Ersatzzeilen ohne Rang (#170): Der Datensatz bis zu einem Tag muss dieselben Ränge haben, egal ob spätere Matches
    schon bekannt sind.
    """
    sackmann = [_row('sackmann', 'Ann Alpha', 'Dora Delta', '20260525', tourney_name='Roland Garros', surface='Clay',
                     winner_rank=40, loser_rank=90)]
    tuk_rows = [_row('tuk', 'Alpha A.', 'Beta B.', day, tourney_name=name, surface='Hard', winner_rank=w, loser_rank=l)
                for day, name, w, l in (('20260803', 'Montreal', 35, 180), ('20260907', 'Guadalajara', 30, 120))]
    espn_rows = [_row('espn', w, l, start, day, tourney_name=name) for w, l, start, day, name in (
        ('Bea Beta', 'Ann Alpha', '20260615', '20260616', 'Queens Club'),
        ('Bea Beta', 'Dora Delta', '20260824', '20260825', 'Cleveland'),
        ('Ann Alpha', 'Bea Beta', '20260831', '20260912', 'US Open'))]  # neuer Rang nach dem Start, vor dem Match

    def ranks(until):
        def known(rows):
            return [dict(r) for r in rows if r['match_date'] <= until]
        rows, _ = build.build(known(sackmann), known(tuk_rows), known(espn_rows))
        return {r['match_date']: (r['winner_rank'], r['loser_rank']) for r in rows if r['source'] == 'espn'}

    everything = ranks('20261231')
    assert everything == {'20260616': (None, 40), '20260825': (180, 90), '20260912': (30, 120)}
    for day in everything:
        assert ranks(day) == {d: r for d, r in everything.items() if d <= day}


def test_build_learns_aliases_but_keeps_different_players_apart():
    sackmann = [
        _row('sackmann', 'Yibing Wu', 'Arthur Fils', '20260525', surface='Clay', tourney_name='Roland Garros'),
        _row('sackmann', 'Arthur Fery', 'Novak Djokovic', '20260525', surface='Clay', tourney_name='Roland Garros', match_num=1),
    ]
    espn_rows = [
        # Überlappung mit Sackmann, chinesische Reihenfolge -> Duplikat, Alias Wu Yibing = Yibing Wu
        _row('espn', 'Wu Yibing', 'Arthur Fils', '20260525', '20260527', tourney_name='Roland Garros'),
        # Später, nur bei ESPN: muss auf den Sackmann-Namen umbenannt werden
        _row('espn', 'Wu Yibing', 'Arthur Fery', '20261005', '20261008', tourney_name='Rolex Shanghai Masters'),
    ]
    tuk_rows = [
        # 'Novak D.' (Dennis Novak) darf nicht mit Novak Djokovic verschmelzen
        _row('tuk', 'Novak D.', 'Arthur Fils', '20261001', '20261002', surface='Hard', tourney_name='China Open'),
    ]
    rows, stats = build.build(sackmann, tuk_rows, espn_rows)

    names = {n for r in rows for n in (r['winner_name'], r['loser_name'])}
    assert 'Wu Yibing' not in names and 'Yibing Wu' in names
    # verschiedene Spieler bleiben getrennt
    assert {'Arthur Fils', 'Arthur Fery', 'Novak Djokovic', 'Novak D.'} <= names
    # das RG-Match vom 27.05. liegt nach dem Sackmann-Stichtag -> zählt als Duplikat
    assert stats['duplicates'] == 1 and stats['espn'] == 1 and stats['tuk'] == 1


@pytest.mark.parametrize('a, b, same', [
    ('Aleksandr Shevchenko', 'Alexander Shevchenko', True), ('Coleman Wong', 'Chak Lam Coleman Wong', True),
    ('Daniel Merida', 'Daniel Merida Aguilar', True), ('SoonWoo Kwon', 'Soon Woo Kwon', True),
    ('Mpetshi G.', 'Giovanni Mpetshi Perricard', True), ('Zhang Zh.', 'Zhang Zhizhen', True),
    ('Arthur Fils', 'Arthur Fery', False), ('Eduardo Nava', 'Emilio Nava', False),
    ('Alexander Zverev', 'Alexander Bublik', False), ('Daniel Altmaier', 'Adolfo Daniel Vallejo', False),
    pytest.param('Jing Jing Lu', 'Jia Jing Lu', False, id='zwei Spielerinnen, kein Teilname'),
    # Issue #40: tennis-data kürzt bei gleichem Nachnamen und Initial weiter aus
    ('Wang Xin.', 'Xin Yu Wang', True), ('Wang Xin.', 'Wang Xinyu', True),
    ('Wang Xiy.', 'Xiyu Wang', True), ('Blanch Dar.', 'Darwin Blanch', True),
    # das Kürzel unterscheidet Spieler mit gleichem Nachnamen und Initial
    ('Wang Xin.', 'Xiyu Wang', False), ('Wang Xiy.', 'Xin Yu Wang', False),
    ('Blanch Dar.', 'Dali Blanch', False), ('Pliskova Ka.', 'Kristyna Pliskova', False),
    ('Wang Xin.', 'Wang Xiy.', False),
    pytest.param('Wang X.', 'Wang Xin.', True, id='kürzeres Kürzel widerspricht nicht'),
    # gleiche Namensteile, andere Reihenfolge oder Trennung
    ('Wang Xinyu', 'Xin Yu Wang', True), ('Ma YeXin', 'Yexin Ma', True),
    ('Wang Xinyu', 'Xiyu Wang', False),
])
def test_same_player_rules(a, b, same):
    assert bool(build._same_player(a, b)) is same


def _clean(rows):
    stats = Counter()
    return build.clean(rows, stats), stats


def test_clean():
    base = dict(source='sackmann', tourney_id='t1', tourney_date='20240101', round='R32', score='6-4 6-4')
    rows = [
        {**base, 'winner_name': 'A', 'loser_name': 'B', 'surface': 'Clay', 'B365W': 1.5, 'B365L': 2.6, 'PSW': 0.97, 'PSL': 29.0},
        {**base, 'winner_name': 'A', 'loser_name': 'B', 'surface': 'Clay'},          # exaktes Duplikat
        {**base, 'winner_name': 'C', 'loser_name': 'D', 'surface': '', 'AvgW': 1.2}, # Quote ohne Gegenquote
    ]
    out, stats = _clean(rows)
    assert len(out) == 2
    assert (out[0]['B365W'], out[0]['PSW'], out[0]['PSL']) == (1.5, None, None)
    assert out[1]['surface'] == 'Hard' and out[1]['AvgW'] is None
    assert stats == Counter(clean_duplicates=1, clean_surface_filled=1, clean_odds_removed=2)


def test_manual_alias():
    sackmann = [_row('sackmann', 'Tomas Barrios Vera', 'Eric Jr. Olivarez', '20260101', surface='Hard', tourney_name='X')]
    tuk_rows = [_row('tuk', 'Barrios M.', 'Alexander Blockx', '20260901', '20260901', surface='Hard', tourney_name='US Open')]
    rows, _ = build.build(sackmann, tuk_rows, [])
    assert rows[-1]['winner_name'] == 'Tomas Barrios Vera'


def test_espn_parse_wta():
    rows = espn.parse(SCOREBOARD, tour='wta')
    assert [(r['winner_name'], r['tour']) for r in rows] == [('X', 'wta')]
    assert rows[0]['best_of'] == 3
    assert rows[0]['country'] == 'China PR'


def test_clean_exchange_and_max_odds():
    base = dict(source='tuk', tourney_id='t1', tourney_date='20260301', round='R32', surface='Hard')
    rows = [
        # Exchange fast ohne Marge: plausibel; Max-Kurse knapp unter 100 % (Bestkurse über alle Bücher): plausibel
        {**base, 'winner_name': 'A', 'loser_name': 'B', 'score': '6-4', 'BFEW': 1.52, 'BFEL': 2.9,
         'MaxW': 1.58, 'MaxL': 2.85},
        # Exchange mit 54 % Überrundung (dünner Markt) und Max-Kurse mit Tippfehler: leeren
        {**base, 'winner_name': 'C', 'loser_name': 'D', 'score': '6-3', 'BFEW': 1.1, 'BFEL': 2.0,
         'MaxW': 3.0, 'MaxL': 3.0},
    ]
    out, stats = _clean(rows)
    assert (out[0]['BFEW'], out[0]['MaxL']) == (1.52, 2.85)
    assert (out[1]['BFEW'], out[1]['BFEL'], out[1]['MaxW'], out[1]['MaxL']) == (None, None, None, None)
    assert stats['clean_odds_removed'] == 2


def test_tuk_load_reads_betfair_and_max(tmp_path, monkeypatch):
    openpyxl = __import__('pytest').importorskip('openpyxl')
    wb = openpyxl.Workbook()
    ws = wb.active
    header = ['ATP', 'Location', 'Tournament', 'Date', 'Series', 'Court', 'Surface', 'Round', 'Best of', 'Winner',
              'Loser', 'WRank', 'LRank', 'WPts', 'LPts', 'W1', 'L1', 'W2', 'L2', 'Comment', 'B365W', 'B365L', 'PSW', 'PSL',
              'MaxW', 'MaxL', 'AvgW', 'AvgL', 'BFEW', 'BFEL']
    ws.append(header)
    from datetime import datetime
    ws.append([1, 'Doha', 'Qatar Open', datetime(2026, 2, 17), 'ATP500', 'Outdoor', 'Hard', '1st Round', 3,
               'Sinner J.', 'Fils A.', 2, 20, 9500, 1800, 6, 4, 6, 3, 'Completed', 1.2, 4.5, None, None, 1.25, 5.0, 1.2, 4.4,
               1.24, 5.1])
    ws.append([1, 'Doha', 'Qatar Open', datetime(2026, 2, 17), 'ATP500', 'Outdoor', 'Hard', '1st Round', 3,
               'Alpha A.', 'Beta B.', 50, 'N/A', 1000, 'N/A', 6, 4, 6, 3, 'Completed'])
    monkeypatch.setitem(tuk.DIRS, 'atp', str(tmp_path))
    wb.save(tmp_path / '2026.xlsx')
    r, unranked = tuk.load([2026])
    rank_columns = ('winner_rank', 'loser_rank', 'winner_rank_points', 'loser_rank_points')
    assert [r[c] for c in rank_columns] == [2, 20, 9500, 1800]
    assert [unranked[c] for c in rank_columns] == [50, None, 1000, None]
    assert (r['BFEW'], r['BFEL'], r['MaxW'], r['MaxL']) == (1.24, 5.1, 1.25, 5.0)
    assert r['PSW'] is None and r['AvgL'] == 4.4


def test_tuk_links_per_tour():
    html = ('<a href="hrjk/2025/2025.xlsx">ATP</a> <a href="hrjk/2025w/2025.xlsx">WTA</a>'
            '<a href="/2014/2014.xls">alt</a>')
    links = tuk.parse_links(html)
    assert links[('atp', 2025)].endswith('/hrjk/2025/2025.xlsx')
    assert links[('wta', 2025)].endswith('/hrjk/2025w/2025.xlsx')
    assert ('atp', 2014) in links
    assert tuk.path(2025, 'wta').endswith(os.path.join('tuk_wta', '2025.xlsx'))  # Windows: '\'


def test_build_keeps_tours_apart():
    """Gleicher Nachname bei Herren und Damen: weder Namen noch Matches oder Quoten werden verknüpft."""
    sackmann = [
        _row('sackmann', 'Mischa Zverev', 'Andy Murray', '20260525', tour='atp', surface='Clay',
             tourney_name='Roland Garros'),
        _row('sackmann', 'Jamie Murray', 'Ana Zverev', '20260525', tour='wta', surface='Clay',
             tourney_name='Roland Garros'),
    ]
    tuk_rows = [
        # ATP-Duplikat mit Quoten -> nur das ATP-Match bekommt sie
        _row('tuk', 'Zverev M.', 'Murray A.', '20260525', '20260527', tour='atp', B365W=1.5, B365L=2.5,
             PSW=1.55, PSL=2.6, AvgW=1.5, AvgL=2.5, court='Outdoor', location='Paris'),
        # neues WTA-Match nach dem Stichtag: 'Murray J.' darf nicht auf die ATP-Seite zeigen
        _row('tuk', 'Murray J.', 'Zverev A.', '20261001', '20261002', tour='wta', surface='Hard',
             tourney_name='China Open', location='Beijing'),
    ]
    rows, stats = build.build(sackmann, tuk_rows, [])

    assert stats['atp_matches'] == 1 and stats['wta_matches'] == 2
    by_tour = {t: [r for r in rows if r['tour'] == t] for t in ('atp', 'wta')}
    atp_names = {n for r in by_tour['atp'] for n in (r['winner_name'], r['loser_name'])}
    wta_names = {n for r in by_tour['wta'] for n in (r['winner_name'], r['loser_name'])}
    assert atp_names == {'Mischa Zverev', 'Andy Murray'}
    assert wta_names == {'Jamie Murray', 'Ana Zverev'}

    atp = by_tour['atp'][0]
    assert (atp['B365W'], atp['PSL']) == (1.5, 2.6)
    # echtes Datum, Indoor/Outdoor und Ort kommen aus dem tennis-data-Duplikat
    assert (atp['match_date'], atp['court'], atp['location']) == ('20260527', 'Outdoor', 'Paris')
    assert atp['tourney_ioc'] == 'FRA'
    wta_rg = next(r for r in by_tour['wta'] if r['source'] == 'sackmann')
    assert wta_rg.get('B365W') in (None, "") and wta_rg['match_date'] == '20260525'


def test_build_attaches_player_metadata():
    sackmann = [_row('sackmann', 'Carlos Alcaraz', 'Jannik Sinner', '20260525', surface='Clay',
                     tourney_name='Roland Garros', winner_id='207989', loser_id='206173', winner_ioc='ESP')]
    espn_rows = [_row('espn', 'Jannik Sinner', 'Carlos Alcaraz', '20260901', '20260905', tourney_name='US Open',
                      country='USA')]
    players = {'atp': [
        {'player_id': '207989', 'name': 'Carlos Alcaraz', 'hand': 'R', 'dob': '20030505', 'ioc': 'ESP'},
        {'player_id': '206173', 'name': 'Jannik Sinner', 'hand': 'R', 'dob': '20010816', 'ioc': 'ITA'},
        # Namensvetter auf der Liste: über die ID trotzdem eindeutig
        {'player_id': '999', 'name': 'Jannik Sinner', 'hand': 'L', 'dob': '19800101', 'ioc': 'AUT'},
    ]}
    rows, _ = build.build(sackmann, [], espn_rows, players)
    us = next(r for r in rows if r['source'] == 'espn')
    assert (us['winner_ioc'], us['winner_dob'], us['loser_ioc']) == ('ITA', '20010816', 'ESP')
    assert us['tourney_ioc'] == 'USA'
    rg = next(r for r in rows if r['source'] == 'sackmann')
    assert rg['tourney_ioc'] == 'FRA' and rg['loser_hand'] == 'R'


SACK_HEADER = ['tourney_id', 'tourney_name', 'surface', 'draw_size', 'tourney_level', 'tourney_date', 'match_num',
               'winner_id', 'winner_seed', 'winner_entry', 'winner_name', 'winner_hand', 'winner_ht', 'winner_ioc',
               'winner_age', 'loser_id', 'loser_seed', 'loser_entry', 'loser_name', 'loser_hand', 'loser_ht',
               'loser_ioc', 'loser_age', 'score', 'best_of', 'round', 'minutes', 'winner_rank', 'winner_rank_points',
               'loser_rank', 'loser_rank_points']


def test_entry_columns_from_sackmann_to_prepare_matches(tmp_path, monkeypatch):
    """#46: Setzung, Entry, Rang-Punkte, Größe und Feldgröße kommen von Sackmann bis in die schlanke A/B-Sicht."""
    import numpy as np
    import pandas as pd

    from src import context, data_loader
    from src.evaluation.predictors import MODEL_COLUMNS, prepare_matches
    from src.sources import common, sackmann
    from tests._rows import write_csv

    assert set(context.ENTRY_COLUMNS) <= set(common.ENTRY_SOURCE_COLUMNS) <= set(common.COLUMNS)
    assert set(common.ENTRY_SOURCE_COLUMNS) <= set(MODEL_COLUMNS)
    assert common.COLUMNS[-len(common.ENTRY_SOURCE_COLUMNS) - 1] == 'source'  # alte Spalten behalten ihre Position

    def line(num, w, l, **kw):
        row = {c: '' for c in SACK_HEADER}
        row.update({'tourney_id': '2023-1', 'tourney_name': 'Testville', 'surface': 'Hard', 'draw_size': '32',
                    'tourney_level': 'A', 'tourney_date': '20230102', 'match_num': num, 'winner_name': w,
                    'loser_name': l, 'score': '6-4 6-4', 'best_of': 3, 'round': 'R32', 'winner_rank': 10,
                    'loser_rank': 50}, **kw)
        return row

    monkeypatch.setattr(sackmann, 'DIR', str(tmp_path))
    # Viele Matches, damit beide Ausrichtungen (A = Sieger, A = Verlierer) vorkommen
    write_csv(sackmann.path(2023), [
        line(i, f'W{i} Win', f'L{i} Lose', winner_seed=str(i % 8 + 1), loser_entry='Q' if i % 2 else 'WC',
             winner_rank_points=str(1000 + i), loser_rank_points=str(100 + i), winner_ht='190', loser_ht='')
        for i in range(1, 21)], SACK_HEADER)
    rows = sackmann.load([2023])
    assert (rows[0]['winner_seed'], rows[0]['loser_entry'], rows[0]['winner_ht'], rows[0]['draw_size']) \
        == ('2', 'Q', '190', '32')

    path = os.path.join(str(tmp_path), 'matches.csv')
    common.write_matches(rows, path)
    df = data_loader.load_matches(refresh=False, path=path)
    assert df['winner_seed'].dtype.kind in 'if' and df['loser_seed'].isna().all() and df['loser_ht'].isna().all()
    assert df['draw_size'].eq(32).all()
    assert set(df['loser_entry']) == {'Q', 'WC'}

    m = prepare_matches(df, with_elo=False, columns=MODEL_COLUMNS)
    assert set(common.ENTRY_SOURCE_COLUMNS) <= set(m.columns)
    assert {0, 1} <= set(m['label'])
    for r in data_loader.records(m, list(m.columns)):
        a_won = r['label'] == 1
        winner_is_a = r['player_a'] == r['winner_name']
        assert winner_is_a == a_won
        _, va, vb = context.ContextState.entry_values(r, a_won)
        a_pre, b_pre = ('winner', 'loser') if a_won else ('loser', 'winner')
        assert va[0] == pytest.approx(r[f'{a_pre}_seed'], nan_ok=True)
        assert vb[0] == pytest.approx(r[f'{b_pre}_seed'], nan_ok=True)
        assert va[2] == float(r[f'{a_pre}_entry'] == 'Q')
        assert vb[2] == float(r[f'{b_pre}_entry'] == 'Q')
        assert vb[-1] == pytest.approx(np.log1p(r[f'{b_pre}_rank_points']))
        assert va[-1] == pytest.approx(np.log1p(r[f'{a_pre}_rank_points']))

    # Ältere matches.csv ohne die neuen Spalten laden weiter
    old = os.path.join(str(tmp_path), 'old.csv')
    pd.read_csv(path, dtype=str).drop(columns=common.ENTRY_SOURCE_COLUMNS).to_csv(old, index=False)
    m_old = prepare_matches(data_loader.load_matches(refresh=False, path=old), with_elo=False, columns=MODEL_COLUMNS)
    assert not set(common.ENTRY_SOURCE_COLUMNS) & set(m_old.columns) and len(m_old) == len(m)
    pd.testing.assert_frame_equal(m_old, m.drop(columns=common.ENTRY_SOURCE_COLUMNS), check_exact=True)


def test_entry_absent_for_sources_without_fields(tmp_path):
    """Ein Datum, Rang oder Name allein reicht nicht aus, um Zusatzangaben zu ergänzen."""
    from src import data_loader
    from src.sources import common
    from tests._rows import match_row

    path = str(tmp_path / "matches.csv")
    rows = [match_row(source, "Ada Beispiel", "Kim Muster", "20240601", "x", "Beispiel")
            for source in ("espn", "kalshi", "polymarket", "tuk")]
    common.write_matches(rows, path)
    m = data_loader.load_matches(path=path, refresh=False)
    assert m[common.ENTRY_SOURCE_COLUMNS].isna().all().all()


@pytest.mark.parametrize('args, ioc', [
    (('Rolex Shanghai Masters', 'Shanghai', 'China PR'), 'CHN'), (('Indian Wells Masters',), 'USA'),
    (('Monte Carlo Masters',), 'MON'), (('BNP Paribas Masters', 'Paris'), 'FRA'),
    (('Davis Cup WG R1: CZE vs AUS',), ''),
])
def test_tourney_country(args, ioc):
    assert tourney_country(*args) == ioc


# ---------------------------------------------------------------- Issue #40: Kurzformen und andere Schreibweisen

def _names(rows):
    return {n for r in rows for n in (r['winner_name'], r['loser_name'])}


# tennis-data kürzt bei gleichem Nachnamen und Initial weiter aus (Paare dazu in test_same_player_rules)
@pytest.mark.parametrize('name, full', [
    *[(n, False) for n in ('Wang Xin.', 'Wang Xiy.', 'Blanch Dar.', 'Wongteanchai Vara.', 'Herbert P.H', 'Zhang Zh.')],
    *[(n, True) for n in ('Xin Yu Wang', 'Wang Xinyu', 'Eric Jr. Olivarez', 'Daniil Medvedev')],
])
def test_long_abbreviations_are_short_forms(name, full):
    assert bool(build._is_full(name)) is full


def test_registry_uses_prefix_and_reference_spelling():
    registry = build.NameRegistry()
    for name in ('Xin Yu Wang', 'Xiyu Wang', 'Dali Blanch', 'Darwin Blanch', 'Na Li', 'Li Na'):
        registry.add_full(name, reference=True)
    registry.add_full('Wang Xinyu')  # ESPN
    assert registry.canonical('Blanch Dar.') == 'Darwin Blanch'
    assert registry.canonical('Blanch D.') == 'Blanch D.'       # zwei Spieler möglich, bleibt offen
    assert registry.canonical('Wang Xin.') == 'Xin Yu Wang'
    assert registry.canonical('Wang Xiy.') == 'Xiyu Wang'
    assert registry.canonical('Wang Xinyu') == 'Xin Yu Wang'    # ESPN-Schreibweise auf die Referenz
    assert registry.canonical('Xinyu Wang') == 'Xin Yu Wang'
    # zwei Referenz-Spieler mit vertauschten Namensteilen bleiben zwei Spieler
    assert registry.canonical('Na Li') == 'Na Li' and registry.canonical('Li Na') == 'Li Na'


def test_build_resolves_long_abbreviations_after_cutoff():
    """Nach dem Sackmann-Ende darf 'Wang Xin.' weder ein eigener Spieler noch ein zweites Match werden."""
    odds = dict(B365W=1.9, B365L=1.9, PSW=1.95, PSL=1.95, AvgW=1.9, AvgL=1.9, BFEW=1.95, BFEL=1.98)
    sackmann = [
        _row('sackmann', 'Xin Yu Wang', 'Hanne Vandewinkel', '20260525', tour='wta', surface='Clay',
             tourney_name='Roland Garros', score='6-3 6-3'),
        _row('sackmann', 'Xiyu Wang', 'Maria Timofeeva', '20260525', tour='wta', surface='Clay',
             tourney_name='Roland Garros', score='6-4 6-4', match_num=1),
    ]
    tuk_rows = [
        # vor dem Stichtag: Duplikat, liefert die Quoten (gingen vorher verloren)
        _row('tuk', 'Wang Xin.', 'Vandewinkel H.', '20260525', '20260526', tour='wta', score='6-3 6-3', **odds),
        # danach: dasselbe Match wie bei ESPN bzw. TennisMyLife
        _row('tuk', 'Wang Xin.', 'Vandewinkel H.', '20260810', '20260814', tour='wta', surface='Hard',
             tourney_name='Cincinnati Open', score='6-4 6-3', **odds),
        _row('tuk', 'Wang Xiy.', 'Timofeeva M.', '20260810', '20260814', tour='wta', surface='Hard',
             tourney_name='Cincinnati Open', score='6-0 3-0 RET', **odds),
        # nur bei tennis-data
        _row('tuk', 'Vandewinkel H.', 'Wang Xin.', '20260920', '20260922', tour='wta', surface='Hard',
             tourney_name='Singapore Open', score='6-1 6-2', **odds),
    ]
    espn_rows = [_row('espn', 'Wang Xinyu', 'Hanne Vandewinkel', '20260810', '20260814', tour='wta',
                      tourney_name='Cincinnati Open', score='6-4 6-3')]
    tml_rows = [_row('tml', 'Xiyu Wang', 'Maria Timofeeva', '20260810', '20260814', tour='wta', surface='Hard',
                     tourney_name='Cincinnati', score='6-0 3-0 RET')]

    rows, stats = build.build(sackmann, tuk_rows, espn_rows, tml_rows=tml_rows)

    assert _names(rows) == {'Xin Yu Wang', 'Xiyu Wang', 'Hanne Vandewinkel', 'Maria Timofeeva'}
    assert stats['unresolved_names'] == [] and stats['tuk_unmatched'] == 0
    assert len(rows) == 5  # 2 Sackmann, 2 in Cincinnati (je einmal), 1 in Singapur
    rg = next(r for r in rows if r['source'] == 'sackmann' and r['winner_name'] == 'Xin Yu Wang')
    assert rg['PSW'] == 1.95
    cincy = [r for r in rows if r['tourney_date'] == '20260810']
    # Priorität TennisMyLife > tennis-data > ESPN: je Match bleibt eine Zeile, mit dem Namen aus dem Datensatz
    assert {(r['source'], r['winner_name']) for r in cincy} == {('tuk', 'Xin Yu Wang'), ('tml', 'Xiyu Wang')}
    assert all(r['BFEW'] == 1.95 for r in cincy)  # Quoten hängen am Match des echten Spielers


def test_build_links_other_first_names_by_score():
    """Anderer Vorname je Quelle: gleicher Gegner, gleiches Fenster und gleiches Ergebnis belegen denselben Spieler."""
    sackmann = [
        _row('sackmann', 'Camila Osorio', 'Storm Hunter', '20260525', tour='wta', surface='Clay',
             tourney_name='Roland Garros', score='6-2 6-2'),
        _row('sackmann', 'Caty Mcnally', 'Ajla Tomljanovic', '20260525', tour='wta', surface='Clay',
             tourney_name='Roland Garros', score='6-1 6-1', match_num=1),
        _row('sackmann', 'Karolina Pliskova', 'Kristyna Pliskova', '20260525', tour='wta', surface='Clay',
             tourney_name='Roland Garros', score='6-4 7-5', match_num=2),
    ]
    tml_rows = [
        _row('tml', 'Camila Osorio', 'Storm Hunter', '20260727', '20260728', tour='wta', surface='Hard',
             tourney_name='Memphis', score='7-5 7-5'),
        _row('tml', 'Ajla Tomljanovic', 'Caty McNally', '20260608', '20260613', tour='wta', surface='Grass',
             tourney_name='Rosmalen', score='6-4 6-4'),
        _row('tml', 'Storm Hunter', 'Karolina Pliskova', '20260608', '20260610', tour='wta', surface='Grass',
             tourney_name='Rosmalen', score='6-3 6-4'),
    ]
    tuk_rows = [
        # tennis-data führt sie als Maria Camila: 'Osorio M.'
        _row('tuk', 'Osorio M.', 'Hunter S.', '20260727', '20260728', tour='wta', score='7-5 7-5', BFEW=1.5, BFEL=2.8),
        _row('tuk', 'Tomljanovic A.', 'Osorio M.', '20260920', '20260922', tour='wta', surface='Hard',
             tourney_name='Singapore Open', score='6-1 6-2'),
    ]
    espn_rows = [
        # ESPN: 'Catherine' statt 'Caty'
        _row('espn', 'Ajla Tomljanovic', 'Catherine McNally', '20260608', '20260613', tour='wta',
             tourney_name='Libema Open', score='6-4 6-4'),
        _row('espn', 'Catherine McNally', 'Storm Hunter', '20261005', '20261006', tour='wta',
             tourney_name='Wuhan Open', score='6-3 6-3'),
        # Schwestern: gleicher Gegner im selben Fenster, aber ein anderes Ergebnis -> anderes Match, andere Spielerin
        _row('espn', 'Storm Hunter', 'Kristyna Pliskova', '20260608', '20260611', tour='wta',
             tourney_name='Libema Open', score='6-2 6-2'),
    ]

    rows, stats = build.build(sackmann, tuk_rows, espn_rows, tml_rows=tml_rows)

    names = _names(rows)
    assert 'Osorio M.' not in names and 'Catherine McNally' not in names
    assert {'Camila Osorio', 'Caty Mcnally', 'Karolina Pliskova', 'Kristyna Pliskova'} <= names
    assert stats['score_matches'] == 2 and stats['unresolved_names'] == []
    memphis = [r for r in rows if r['tourney_date'] == '20260727']
    assert len(memphis) == 1 and memphis[0]['BFEW'] == 1.5
    # das Match gibt es nur einmal, spätere Zeilen tragen den Namen aus dem Datensatz
    rosmalen = [r for r in rows if r['tourney_date'] == '20260608']
    assert len([r for r in rosmalen if 'Caty Mcnally' in (r['winner_name'], r['loser_name'])]) == 1
    assert next(r for r in rows if r['tourney_date'] == '20260920')['loser_name'] == 'Camila Osorio'
    assert next(r for r in rows if r['tourney_date'] == '20261005')['winner_name'] == 'Caty Mcnally'
    # beide Pliskova-Matches bleiben erhalten
    assert len([r for r in rosmalen if 'Storm Hunter' in (r['winner_name'], r['loser_name'])]) == 2


def test_build_reports_unresolved_short_forms():
    sackmann = [_row('sackmann', 'Arthur Fils', 'Novak Djokovic', '20260525', surface='Clay', tourney_name='Roland Garros')]
    # 'Novak D.' ist Dennis Novak, den der Datensatz nicht kennt: bleibt stehen, wird aber gemeldet
    tuk_rows = [_row('tuk', 'Novak D.', 'Fils A.', '20261001', '20261002', surface='Hard', tourney_name='China Open',
                     score='6-4 6-4')]
    rows, stats = build.build(sackmann, tuk_rows, [])
    assert stats['unresolved_names'] == [['atp', 'Novak D.', 1]]


def test_score_match_never_merges_two_reference_players():
    """Führt Sackmann zwei Namen als verschiedene Spieler, verbindet auch ein gleiches Ergebnis sie nicht."""
    sackmann = [
        _row('sackmann', 'Storm Hunter', 'Jia Jing Lu', '20260420', tour='wta', surface='Clay', tourney_name='Madrid',
             score='6-3 6-4'),
        _row('sackmann', 'Jing Jing Lu', 'Maria Timofeeva', '20260525', tour='wta', surface='Clay',
             tourney_name='Roland Garros', score='6-1 6-1'),
        _row('sackmann', 'Albert Ramos', 'Arthur Fils', '20260420', tour='atp', surface='Clay', tourney_name='Madrid',
             score='7-6(4) 6-4'),
    ]
    tuk_rows = [
        # tennis-data verwechselt die Spielerin: dasselbe Match, aber kein Alias zwischen den beiden
        _row('tuk', 'Hunter S.', 'Jing Jing Lu', '20260420', '20260422', tour='wta', score='6-3 6-4', PSW=1.4, PSL=3.0),
        # Doppelname nur bei tennis-data
        _row('tuk', 'Ramos-Vinolas A.', 'Fils A.', '20260420', '20260423', tour='atp', score='7-6 6-4', PSW=2.1, PSL=1.8),
    ]
    rows, stats = build.build(sackmann, tuk_rows, [])
    assert {'Jia Jing Lu', 'Jing Jing Lu', 'Albert Ramos'} <= _names(rows) and 'Ramos-Vinolas A.' not in _names(rows)
    assert stats['score_matches'] == 2 and stats['tuk_unmatched'] == 0
    assert next(r for r in rows if r['loser_name'] == 'Jia Jing Lu')['PSW'] == 1.4
    assert next(r for r in rows if r['winner_name'] == 'Albert Ramos')['PSL'] == 1.8


def test_manual_alias_for_changed_names():
    sackmann = [_row('sackmann', 'Daria Saville', 'Storm Hunter', '20180521', tour='wta', surface='Clay',
                     tourney_name='Roland Garros', score='6-4 6-4')]
    tuk_rows = [_row('tuk', 'Gavrilova D.', 'Hunter S.', '20180521', '20180523', tour='wta', score='6-4 6-4', PSW=1.5, PSL=2.7)]
    rows, stats = build.build(sackmann, tuk_rows, [])
    assert rows[0]['PSW'] == 1.5 and stats['tuk_unmatched'] == 0
