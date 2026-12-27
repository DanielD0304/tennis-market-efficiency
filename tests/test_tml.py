"""
Tests für die Quelle TennisMyLife (src/sources/tml.py) und ihre Einbindung in build.py.
Ohne Netz. Alle Zeilen sind erfunden: die echten Dateien dürfen laut Nutzungsbedingungen nicht weitergegeben werden.
"""
import os
import time

import pytest

from src.sources import build, tml
from src.sources.common import COLUMNS
from tests._rows import match_row, write_csv

HEADER = ['tourney_id', 'tourney_name', 'surface', 'draw_size', 'tourney_level', 'indoor', 'tourney_date',
          'match_num', 'winner_id', 'winner_seed', 'winner_entry', 'winner_name', 'winner_hand', 'winner_ht',
          'winner_ioc', 'winner_age', 'winner_rank', 'winner_rank_points', 'loser_id', 'loser_seed', 'loser_entry',
          'loser_name', 'loser_hand', 'loser_ht', 'loser_ioc', 'loser_age', 'loser_rank', 'loser_rank_points',
          'score', 'best_of', 'round', 'minutes', 'w_ace', 'w_df', 'w_svpt', 'w_1stIn', 'w_1stWon', 'w_2ndWon',
          'w_SvGms', 'w_bpSaved', 'w_bpFaced', 'l_ace', 'l_df', 'l_svpt', 'l_1stIn', 'l_1stWon', 'l_2ndWon',
          'l_SvGms', 'l_bpSaved', 'l_bpFaced']


def _line(tid, name, level, day, w, l, rnd='R32', score='6-4 6-4', indoor='O', surface='Hard', num=1, stats=True,
          w_age='25.0', **kw):
    row = {c: '' for c in HEADER}
    row.update({'tourney_id': tid, 'tourney_name': name, 'surface': surface, 'tourney_level': level, 'indoor': indoor,
                'tourney_date': day, 'match_num': num, 'winner_name': w, 'loser_name': l, 'winner_hand': 'R',
                'winner_ioc': 'AAA', 'winner_age': w_age, 'winner_rank': 10, 'loser_hand': 'L', 'loser_ioc': 'BBB',
                'loser_age': '30.5', 'loser_rank': 40, 'score': score, 'best_of': 3, 'round': rnd, 'minutes': 95})
    if stats:
        row.update({'w_ace': 7, 'w_df': 2, 'w_svpt': 70, 'w_1stIn': 45, 'w_1stWon': 34, 'w_2ndWon': 14, 'w_SvGms': 10,
                    'w_bpSaved': 3, 'w_bpFaced': 4, 'l_ace': 3, 'l_df': 4, 'l_svpt': 75, 'l_1stIn': 44,
                    'l_1stWon': 29, 'l_2ndWon': 13, 'l_SvGms': 10, 'l_bpSaved': 5, 'l_bpFaced': 8})
    row.update(kw)
    return row


def _write(path, rows):
    write_csv(path, rows, HEADER)


def _files(tmp_path):
    d = str(tmp_path)
    _write(os.path.join(d, '2026.csv'), [
        # Haupttour: ein Datum je Match
        _line('2026-900', 'Testville Open', '250', '20260914', 'Ann Alpha', 'Bea Beta', 'R32', num=1),
        _line('2026-900', 'Testville Open', '250', '20260916', 'Ann Alpha', 'Cid Gamma', 'R16', '6-3 2-1 RET',
              indoor='I', num=2),
        _line('2026-901', 'Bigtown Masters', '1000', '20261005', 'Dan Delta', 'Eve Epsilon', 'R64', 'W/O', stats=False),
        {**_line('2026-902', 'Kaputt', '250', '', 'X', 'Y')},        # ohne Datum: fällt weg
    ])
    _write(os.path.join(d, '2026_atp_quali.csv'), [
        _line('2026-900', 'Testville Open', '250', '20260912', 'Fay Zeta', 'Gus Eta', 'Q1'),
    ])
    _write(os.path.join(d, '2026_challenger.csv'), [
        # Challenger: alle Matches tragen den Turnierstart
        _line('2026-3000', 'Lima Challenger', 'C', '20260921', 'Hal Theta', 'Ivy Iota', 'R32', surface='Clay'),
        _line('2026-3000', 'Lima Challenger', 'C', '20260921', 'Hal Theta', 'Jon Kappa', 'R16', surface='Clay', num=2),
    ])
    _write(os.path.join(d, 'ongoing_tourneys.csv'), [
        # steht schon in der Jahresdatei
        _line('2026-900', 'Testville Open', '250', '20260914', 'Ann Alpha', 'Bea Beta', 'R32', num=1),
        _line('2026-903', 'Laufend Open', '500', '20261109', 'Ann Alpha', 'Dan Delta', 'R32'),
    ])
    _write(os.path.join(d, '2026_wta.csv'), [
        _line('2026-1100', 'Damenstadt', '1000', '20260914', 'Kim Lambda', 'Lea My', 'R32'),
        _line('2026-1101', 'Kleinstadt', '250', '20260921', 'Kim Lambda', 'Mia Ny', 'R32'),
    ])
    return d


@pytest.fixture
def tml_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(tml, 'DIR', _files(tmp_path))
    return tml.DIR


def test_load_maps_to_common_schema(tml_dir):
    rows = tml.load([2025, 2026], tour='atp', levels=('main', 'challenger', 'itf'))
    by = {(r['tourney_name'], r['round']): r for r in rows}
    assert len(rows) == 7  # 2 + W/O + Quali + 2 Challenger + 1 laufend, das Doppel und die Zeile ohne Datum fehlen
    assert {r['source'] for r in rows} == {'tml'} and {r['tour'] for r in rows} == {'atp'}

    first, second, quali = by[('Testville Open', 'R32')], by[('Testville Open', 'R16')], by[('Testville Open', 'Q1')]
    # Turnierstart = frühester Tag inklusive Qualifikation, match_date = Tag des Matches
    assert {r['tourney_date'] for r in (first, second, quali)} == {'20260912'}
    assert (first['match_date'], second['match_date'], quali['match_date']) == ('20260914', '20260916', '20260912')
    assert first['tourney_id'] == 'tml-2026-900'
    assert (first['level'], quali['level'], first['tourney_level']) == ('main', 'main', 'A')
    assert (first['court'], second['court']) == ('Outdoor', 'Indoor')
    assert (second['status'], second['score']) == ('RET', '6-3 2-1 RET')
    assert (first['w_svpt'], first['l_bpFaced'], first['minutes']) == ('70', '8', '95')
    # Alter 25,0 am 14.09.2026 -> geboren um den 14.09.2001
    assert first['winner_dob'] in ('20010913', '20010914', '20010915')

    wo = by[('Bigtown Masters', 'R64')]
    assert (wo['status'], wo['tourney_level'], wo['w_svpt']) == ('W/O', 'M', '')
    ch = by[('Lima Challenger', 'R16')]
    assert (ch['level'], ch['tourney_level'], ch['surface']) == ('challenger', 'C', 'Clay')
    assert ch['match_date'] == ch['tourney_date'] == '20260921'  # nur der Turnierstart bekannt
    assert by[('Laufend Open', 'R32')]['tourney_level'] == 'A'

    assert len(tml.load([2026], tour='atp', levels=('main',))) == 5
    assert tml.load([2026], tour='atp', levels=('itf',)) == []
    wta = tml.load([2026], tour='wta', levels=('main', 'challenger'))
    assert [(r['tour'], r['level'], r['tourney_level']) for r in wta] == [('wta', 'main', 'PM'), ('wta', 'main', 'I')]


class _Response:
    def __init__(self, content):
        self.content = content


def test_download_refreshes_and_keeps_old_file_on_error(tmp_path, monkeypatch):
    monkeypatch.setattr(tml, 'DIR', str(tmp_path))
    good = b'tourney_id,tourney_name\n2026-900,Testville Open\n'
    calls = []

    def fake_get(url, **kw):
        calls.append(url.replace(tml.BASE_URL + '/', ''))
        if 'challenger' in url:
            return _Response(b'<html>Fehlerseite</html>')
        if 'quali' in url:
            return None  # 404
        return _Response(good)

    monkeypatch.setattr(tml, 'http_get', fake_get)
    loaded = tml.download([2026], tour='atp', levels=('main', 'challenger'))
    assert calls == ['2026.csv', 'ongoing_tourneys.csv', 'atp_quali/2026_atp_quali.csv', '2026_challenger.csv',
                     'challenger_ongoing_tourneys.csv']
    assert loaded == [('main', 2026), ('main', 'ongoing')]
    assert sorted(os.listdir(tmp_path)) == ['2026.csv', 'ongoing_tourneys.csv']  # keine Fehlerseite gespeichert

    # Frische Dateien werden nicht neu geladen, alte schon; ein Fehler lässt die alte Datei stehen
    calls.clear()
    tml.download([2026], tour='atp', levels=('main',), ongoing=False)
    assert calls == ['atp_quali/2026_atp_quali.csv']
    old = time.time() - 30 * 3600
    os.utime(tml.path(2026), (old, old))
    monkeypatch.setattr(tml, 'http_get', lambda url, **kw: _Response(b'<html>kaputt</html>'))
    assert tml.download([2026], tour='atp', levels=('main',), ongoing=False) == []
    assert open(tml.path(2026), 'rb').read() == good
    # WTA hat nur die Haupttour
    assert tml.kinds(('main', 'challenger', 'itf'), 'wta') == ['main']


def _sack(w, l, day, name='Roland Garros', **kw):
    return match_row('sackmann', w, l, day, f'S-{name}', name, surface='Clay', tourney_level='G', match_num=1,
                     round='R32', score='6-1 6-1', **kw)


def _other(source, w, l, day, name, **kw):
    return match_row(source, w, l, day, f'{source}-x', name, match_num=0, round='', best_of=3, score='', **kw)


def test_build_uses_tml_after_sackmann(tml_dir):
    tml_rows = tml.load([2026], tour='atp', levels=('main', 'challenger'))
    # Vor dem Sackmann-Ende: dasselbe Match wie bei Sackmann (dort ohne Stats) und eins, das Sackmann nicht kennt
    _write(os.path.join(tml_dir, '2025.csv'), [
        _line('2026-520', 'Roland Garros', 'G', '20260528', 'Nia Xi', 'Oda Omikron', 'R32', surface='Clay'),
        _line('2026-520', 'Roland Garros', 'G', '20260526', 'Pam Pi', 'Rae Rho', 'R64', surface='Clay'),
    ])
    tml_rows += tml.load([2025], tour='atp', levels=('main',))

    sack = [_sack('Nia Xi', 'Oda Omikron', '20260525'), _sack('Sam Sigma', 'Tom Tau', '20260601', name='Stuttgart')]
    tuk_rows = [_other('tuk', 'Alpha A.', 'Beta B.', '20260914', 'Testville', B365W=1.5, B365L=2.6, PSW=1.55,
                       PSL=2.6, location='Testville')]
    espn_rows = [
        _other('espn', 'Ann Alpha', 'Cid Gamma', '20260917', 'Testville Open'),   # Zeitzone: einen Tag später
        _other('espn', 'Uma Ypsilon', 'Vic Phi', '20260919', 'Testville Open'),   # nur bei ESPN
    ]
    markets = [_other('kalshi', 'Hal Theta', 'Jon Kappa', '20260924', 'Lima', level='challenger', tourney_level='C')]
    players = {'atp': [{'player_id': '1', 'name': 'Ann Alpha', 'hand': 'L', 'dob': '19990101', 'ioc': 'GER'}]}

    rows, stats = build.build(sack, tuk_rows, espn_rows, players, markets, tml_rows)
    by = {(r['winner_name'], r['loser_name']): r for r in rows}

    # Sackmann hat Vorrang, bekommt aber Stats, Matchdatum und Halle/Freiluft aus TennisMyLife
    rg = by[('Nia Xi', 'Oda Omikron')]
    assert (rg['source'], rg['w_svpt'], rg['match_date'], rg['court']) == ('sackmann', '70', '20260528', 'Outdoor')
    assert stats['tml_stats_filled'] == 1
    assert ('Pam Pi', 'Rae Rho') not in by  # vor dem Sackmann-Ende und dort unbekannt: verworfen

    # Nach dem Sackmann-Ende: TennisMyLife ist die Quelle, tennis-data liefert die Quoten, ESPN nur noch Neues
    first = by[('Ann Alpha', 'Bea Beta')]
    assert (first['source'], first['B365W'], first['PSL'], first['w_ace']) == ('tml', 1.5, 2.6, '7')
    assert by[('Ann Alpha', 'Cid Gamma')]['source'] == 'tml'
    only_espn = by[('Uma Ypsilon', 'Vic Phi')]
    assert (only_espn['source'], only_espn['surface']) == ('espn', 'Hard')  # Untergrund aus dem TML-Turnier
    assert sum(r['source'] == 'espn' for r in rows) == 1
    assert stats['tml'] == 7 and stats['tuk'] == 0 and stats['espn'] == 1

    # Challenger: nur der Turnierstart bekannt, das Matchdatum kommt vom Markt, der Markt selbst fällt als Duplikat weg
    ch = by[('Hal Theta', 'Jon Kappa')]
    assert (ch['source'], ch['level'], ch['tourney_date'], ch['match_date']) == ('tml', 'challenger', '20260921',
                                                                                  '20260924')
    assert stats['kalshi_duplicates'] == 1 and not any(r['source'] == 'kalshi' for r in rows)

    # Spielerdaten: aus der Spielerliste, sonst Hand/Land der Zeile und das genäherte Geburtsdatum
    assert (first['winner_hand'], first['winner_ioc'], first['winner_dob']) == ('L', 'GER', '19990101')
    assert (first['loser_hand'], first['loser_ioc']) == ('L', 'BBB') and first['loser_dob'].startswith('1996')
    assert first['court'] == 'Outdoor' and by[('Ann Alpha', 'Cid Gamma')]['court'] == 'Indoor'


@pytest.fixture
def empty_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(tml, 'DIR', str(tmp_path))
    return tml.DIR


def _late_rank_rows(directory, late):
    """WTA nach dem Sackmann-Ende: TennisMyLife mit den Rängen late (Liste danach), tennis-data mit denen vor dem Turnier."""
    ranks = dict(winner_rank=late[0], winner_rank_points=late[1], loser_rank=late[2], loser_rank_points=late[3])
    _write(os.path.join(directory, '2026_wta.csv'), [
        _line('2026-1100', 'Damenstadt', '1000', '20260914', 'Kim Lambda', 'Lea My', 'R32', **ranks),
        _line('2026-1100', 'Damenstadt', '1000', '20260914', 'Kim Lambda', 'Mia Ny', 'R16', '7-5 7-5', num=2, **ranks),
        _line('2026-1102', 'Teamcup', '250', '20261012', 'Lea My', 'Kim Lambda', 'RR', **ranks),   # nicht bei tennis-data
        _line('2026-1102', 'Teamcup', '250', '20261012', 'Pia Rho', 'Mia Ny', 'RR', num=2, **ranks),
        _line('2026-1103', 'Endstadt', '250', '20261102', 'Kim Lambda', 'Pia Rho', 'R32', **ranks),
        _line('2026-1103', 'Endstadt', '250', '20261102', 'Mia Ny', 'Lea My', 'R32', num=2, **ranks),
    ])
    tml_rows = tml.load([2026], tour='wta')
    assert all(r[c] == '' for r in tml_rows for c in tml.RANK_COLUMNS)
    grass = dict(tour='wta', surface='Grass', tourney_level='I', round='R32')
    sack = [match_row('sackmann', 'Lea My', 'Ute Phi', '20260601', '2026-1', 'Rasenstadt', match_num=1, score='6-1 6-1',
                      winner_rank=55, loser_rank=60, **grass),
            match_row('sackmann', 'Vera Chi', 'Wilma Psi', '20260601', '2026-1', 'Rasenstadt', match_num=2, score='6-2 6-2',
                      winner_rank='', loser_rank='', **grass)]

    def tuk(w, l, day, name, w_rank, l_rank, **kw):
        points = {f'{s}_rank_points': r and r * 10 for s, r in (('winner', w_rank), ('loser', l_rank))}
        return _other('tuk', w, l, day, f'{name} Open', tour='wta', location=name, winner_rank=w_rank, loser_rank=l_rank,
                      B365W=2.0, B365L=1.8, **points, **kw)
    tuk_rows = [
        tuk('Chi V.', 'Psi W.', '20260601', 'Rasenstadt', 70, 71),
        tuk('Lambda K.', 'My L.', '20260915', 'Damenstadt', 80, 50),
        tuk('Ny M.', 'Lambda K.', '20260917', 'Damenstadt', 30, 80),   # Sieger und Verlierer vertauscht
        tuk('Lambda K.', 'Rho P.', '20261103', 'Endstadt', 7, 90),
        tuk('Ny M.', 'My L.', '20261103', 'Endstadt', 28, None),       # 'N/A': kein Rang
    ]
    espn_rows = [_other('espn', 'Kim Lambda', 'Ute Phi', '20260923', 'Nachbarort Open', tour='wta')]
    rows, stats = build.build(sack, tuk_rows, espn_rows, None, (), tml_rows)
    return {(r['winner_name'], r['loser_name']): r for r in rows}, stats


def test_wta_ranks_never_from_the_list_after_the_tournament(empty_dir):
    """TennisMyLife führt bei der WTA teils die Rangliste nach dem Turnier (#179): Kein Wert davon darf in den Datensatz."""
    by, stats = _late_rank_rows(empty_dir, (33, 1900, 44, 1400))

    def ranks(w, l):
        return tuple(by[(w, l)].get(c) or None for c in tml.RANK_COLUMNS)

    assert {r['source'] for r in by.values()} == {'sackmann', 'tml', 'espn'}
    assert ranks('Kim Lambda', 'Lea My') == (80, 50, 800, 500)
    assert ranks('Kim Lambda', 'Mia Ny') == (80, 30, 800, 300)        # Seiten von tennis-data getauscht
    assert ranks('Kim Lambda', 'Ute Phi') == (80, 60, None, None)     # ESPN erbt den Rang von vor dem Turnier
    # ohne tennis-data: der letzte frühere Rang, nie der aus Endstadt danach, und leer, wenn es keinen gibt
    assert ranks('Lea My', 'Kim Lambda') == (50, 80, None, None)
    assert ranks('Pia Rho', 'Mia Ny') == (None, 30, None, None)
    assert stats['ranks_without_tuk'] == 4
    # Nennt tennis-data keinen Rang, bleibt er leer, auch wenn es einen früheren gab
    assert ranks('Mia Ny', 'Lea My') == (28, None, 280, None)
    assert ranks('Vera Chi', 'Wilma Psi') == (None,) * 4              # Sackmann-Zeilen bleiben, wie sie sind
    assert by[('Vera Chi', 'Wilma Psi')]['B365W'] == 2.0

    # die Ränge von TennisMyLife haben keinen Einfluss
    def dataset(rows):
        return {k: {c: r.get(c) for c in COLUMNS} for k, r in rows.items()}
    assert dataset(_late_rank_rows(empty_dir, (1, 9999, 2, 8888))[0]) == dataset(by)


def test_atp_keeps_tml_ranks(empty_dir):
    """Bei der ATP gilt der Rang von TennisMyLife. Ein leerer heißt 'ohne Rang' und wird nirgends her gefüllt."""
    _write(os.path.join(empty_dir, '2026.csv'), [
        _line('2026-900', 'Testville Open', '250', '20260914', 'Ann Alpha', 'Bea Beta'),
        _line('2026-900', 'Testville Open', '250', '20260915', 'Cid Gamma', 'Dan Delta', num=2, winner_rank='',
              loser_rank=''),
        _line('2026-901', 'Bigtown', '250', '20261005', 'Ann Alpha', 'Bea Beta', '6-1 6-1', loser_rank=''),
    ])
    tuk_rows = [_other('tuk', w, l, day, 'Testville', location='Testville', winner_rank=11, loser_rank=41)
                for w, l, day in (('Alpha A.', 'Beta B.', '20260914'), ('Gamma C.', 'Delta D.', '20260915'))]
    sack = [_sack('Sam Sigma', 'Tom Tau', '20260601', name='Stuttgart')]
    rows, stats = build.build(sack, tuk_rows, [], None, (), tml.load([2026], tour='atp', levels=('main',)))
    got = {(r['tourney_name'], r['winner_name']): (r['winner_rank'], r['loser_rank']) for r in rows if r['source'] == 'tml'}
    assert got == {('Testville Open', 'Ann Alpha'): ('10', '40'), ('Testville Open', 'Cid Gamma'): ('', ''),
                   ('Bigtown', 'Ann Alpha'): ('10', '')}
    assert not stats.get('ranks_without_tuk')


@pytest.mark.parametrize('tour, file', [('atp', '2026.csv'), ('wta', '2026_wta.csv')])
def test_late_ranks_are_reported(empty_dir, tour, file):
    """Weicht die Rangliste eines Turniers von tennis-data ab, fällt das auf, einzelne Abweichungen nicht (#179)."""
    trees = ('Alder', 'Birke', 'Cypresse', 'Dorn', 'Eibe', 'Fichte', 'Ginster', 'Holunder', 'Ilex', 'Jasmin', 'Kiefer',
             'Linde', 'Mistel', 'Nuss', 'Olive', 'Pappel')
    names = [f'{first} {last}' for first, last in zip(('Anna', 'Berta', 'Clara', 'Dora') * 4, trees)]

    def late_ranks(shift, swapped=()):
        lines, tuk_rows = [], []
        for i in range(8):
            pair = ((names[2 * i], 20 + i), (names[2 * i + 1], 60 + i))
            lines.append(_line('2026-950', 'Baumstadt', '250', '20260914', pair[0][0], pair[1][0], num=i,
                               winner_rank=20 + i - shift(i), loser_rank=60 + i))
            (w, w_rank), (l, l_rank) = reversed(pair) if i in swapped else pair
            w, l = (f'{n.split()[1]} {n[0]}.' for n in (w, l))
            tuk_rows.append(_other('tuk', w, l, '20260914', 'Baumstadt Open', tour=tour, location='Baumstadt',
                                   winner_rank=w_rank, loser_rank=l_rank))
        _write(os.path.join(empty_dir, file), lines)
        sack = [match_row('sackmann', 'Sam Sigma', 'Tom Tau', '20260601', '2026-1', 'Stuttgart', tour=tour, match_num=1,
                          round='R32', score='6-1 6-1')]
        rows, stats = build.build(sack, tuk_rows, [], None, (), tml.load([2026], tour=tour, levels=('main',)))
        assert sum(r['source'] == 'tml' for r in rows) == 8
        return stats['late_ranks']

    assert late_ranks(lambda i: 5) == [[tour, '20260914', 'Baumstadt', 8, 16]]
    assert late_ranks(lambda i: 5 if i < 2 else 0) == []
    assert late_ranks(lambda i: 0, swapped=(3, 4, 5)) == []


@pytest.mark.parametrize('ranks, reported', [
    pytest.param([(1, 1)] * 12 + [(2, 3)] * 4, True, id='75_percent_same'),
    pytest.param([(1, 1)] * 13 + [(2, 3)] * 3, False, id='81_percent_same'),
    pytest.param([(2, 3)] * 15, False, id='too_few_ranks'),
    pytest.param([(2, 3)] * 15 + [(None, 3), (2, None)] * 5, False, id='missing_ranks_do_not_count'),
])
def test_late_ranks_threshold(ranks, reported):
    found = build._late_ranks({('Baumstadt', '20260914'): ranks})
    assert found == ([['20260914', 'Baumstadt', 4, 16]] if reported else [])


@pytest.mark.parametrize('row, days', [
    pytest.param({'source': 'tml', 'tourney_date': '20260912', 'match_date': '20260916'}, 4, id='exact'),
    pytest.param({'source': 'tml', 'tourney_date': '20260921', 'match_date': '20260921'}, 17, id='start_only'),
])
def test_window_width(row, days):
    lo, hi = build._window(row)
    assert (hi - lo).days == days


def test_entry_columns_pass_through_and_fill_sackmann_gaps(tml_dir):
    """#46: TML liefert Setzung, Entry, Rang-Punkte, Größe und Feldgröße; Sackmann behält Vorrang, Lücken füllt TML."""
    entry = dict(draw_size='32', winner_seed='1', winner_entry='', winner_rank_points='4000', winner_ht='188',
                 loser_seed='', loser_entry='Q', loser_rank_points='350', loser_ht='180')
    _write(os.path.join(tml_dir, '2025.csv'), [
        _line('2026-520', 'Roland Garros', 'G', '20260528', 'Nia Xi', 'Oda Omikron', 'R32', surface='Clay', **entry),
        _line('2026-520', 'Roland Garros', 'G', '20260529', 'Pam Pi', 'Rae Rho', 'R32', surface='Clay', **entry),
    ])
    tml_rows = tml.load([2025], tour='atp', levels=('main',))
    first = next(r for r in tml_rows if r['winner_name'] == 'Nia Xi')
    assert {k: first[k] for k in entry} == entry

    sack = [
        # gleiche Reihenfolge, Sackmann ohne die Spalten: alles aus TML
        _sack('Nia Xi', 'Oda Omikron', '20260525'),
        # andere Reihenfolge (Sieger/Verlierer vertauscht): Seiten werden getauscht; eigene Werte bleiben stehen
        _sack('Rae Rho', 'Pam Pi', '20260525', winner_seed='7', winner_ht='', loser_entry=''),
    ]
    rows, stats = build.build(sack, [], [], None, (), tml_rows)
    by = {(r['winner_name'], r['loser_name']): r for r in rows}
    same = by[('Nia Xi', 'Oda Omikron')]
    assert same['source'] == 'sackmann' and {k: same.get(k) or '' for k in entry} == entry
    swapped = by[('Rae Rho', 'Pam Pi')]
    assert swapped['source'] == 'sackmann'
    assert (swapped['winner_seed'], swapped['winner_entry'], swapped['winner_rank_points'], swapped['winner_ht']) \
        == ('7', 'Q', '350', '180')    # Sackmann-Setzung bleibt, der Rest von der TML-Verliererseite
    assert (swapped['loser_seed'], swapped['loser_rank_points'], swapped['loser_ht'], swapped['draw_size']) \
        == ('1', '4000', '188', '32')
    assert stats['tml_entry_filled'] == 2


@pytest.mark.parametrize('conflict', [{'round': 'Q1'}, {'round': ''}, {'level': 'challenger'},
                                      {'loser_name': 'Oli Omikron'}])
def test_entry_keine_ergaenzung_bei_unsicherer_zuordnung(conflict):
    dst = _sack('Nia Xi', 'Oda Omikron', '20260525')
    src = dict(dst, source='tml', winner_seed='8', loser_ht='180', draw_size='32', **conflict)
    before = dst.copy()
    assert not build._copy_entry(src, dst, True)
    assert dst == before


def test_window_for_start_date_only_rows():
    assert not build._start_date_only({'source': 'espn', 'tourney_date': '20260921', 'match_date': '20260921'})
    # Qualifikation: Datum = Start des Hauptfelds, gespielt in der Woche davor
    quali = {'source': 'tml', 'tourney_date': '20260629', 'match_date': '20260629', 'round': 'Q1'}
    lo, hi = build._window(quali)
    assert lo <= build._date('20260620') and hi >= build._date('20260629')


def test_build_matches_quali_market_a_week_before_main_draw():
    tml_rows = [{'tour': 'atp', 'level': 'main', 'tourney_id': 'tml-2026-540', 'tourney_name': 'Wimbledon',
                 'surface': 'Grass', 'tourney_level': 'G', 'tourney_date': '20260629', 'match_date': '20260629',
                 'match_num': 1, 'round': 'Q1', 'winner_name': 'Ann Alpha', 'loser_name': 'Bea Beta',
                 'score': '6-4 6-4', 'status': 'completed', 'source': 'tml', 'w_svpt': '60'}]
    sack = [_sack('Cid Gamma', 'Dan Delta', '20260525')]
    mk = [_other('kalshi', 'Ann Alpha', 'Bea Beta', '20260622', 'Wimbledon Men Singles')]
    rows, stats = build.build(sack, [], [], None, mk, tml_rows)
    assert [r['source'] for r in rows if r['winner_name'] == 'Ann Alpha'] == ['tml']
    assert stats['kalshi_duplicates'] == 1
