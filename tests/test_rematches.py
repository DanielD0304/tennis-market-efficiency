"""
Quoten am falschen Match (#83). Dieselbe Paarung spielt binnen 16 Tagen noch einmal: Quoten, Stats und Spieltag gehören
zum richtigen der beiden Matches. Und falsche Quoten in der Quelle: geleert, wenn beide Märkte widersprechen.
Alle Zeilen sind erfunden.
"""
import os
import subprocess
import sys

import pytest

from src.sources import build, markets
from tests._rows import match_row

A, B = 'Ann Alpha', 'Bea Beta'
FILL = 'Sam Sigma', 'Tom Tau'  # setzt das Ende der Sackmann-Daten


def _sack(w, l, start, rnd, score, name, **kw):
    return match_row('sackmann', w, l, start, f'S-{name}', name, round=rnd, score=score, match_num=1, surface='Hard', **kw)


def _tml(w, l, start, rnd, score, name, **kw):
    return match_row('tml', w, l, start, f'tml-{name}', name, round=rnd, score=score, match_num=1, surface='Hard', **kw)


def _tuk(w, l, start, day, rnd, score, name, odds=1.5, **kw):
    return {**match_row('tuk', w, l, start, f'tuk-{name}', name, round=rnd, score=score, match_num=1, surface='Hard',
                        location=name, B365W=odds, B365L=2.6, PSW=odds, PSL=2.6, **kw), 'match_date': day}


def _market(source, w, l, day, name, **kw):
    return match_row(source, w, l, day, f'{source}-{name}-{day}', name, round='', score='', match_num=0, **kw)


def _build(sack=(), tuk=(), espn=(), market=(), tml=(), end='20260601'):
    rows = [*sack, _sack(*FILL, end, 'R32', '6-1 6-1', 'Endstadt')]
    out, stats = build.build(rows, list(tuk), list(espn), {}, list(market), list(tml))
    return [r for r in out if {r['winner_name'], r['loser_name']} == {A, B}], stats


def _by(rows):
    return {r['tourney_name']: r for r in rows}


# Woche 1 ohne eigene Quote, Woche 2 mit: die Quote darf nicht an Woche 1 hängen bleiben
@pytest.mark.parametrize("swap", [False, True])
def test_odds_and_day_go_to_the_second_match(swap):
    second = (B, A) if swap else (A, B)
    rows, stats = _build(sack=[_sack(A, B, '20240603', 'QF', '6-4 6-4', 'Rosenheim'),
                               _sack(*second, '20240610', 'SF', '7-5 6-3', 'Altstadt')],
                         tuk=[_tuk(*second, '20240610', '20240615', 'SF', '7-5 6-3', 'Altstadt')])
    by = _by(rows)
    assert (by['Altstadt']['B365W'], by['Altstadt']['match_date']) == (1.5, '20240615')
    assert by['Rosenheim'].get('B365W') in (None, "") and by['Rosenheim']['match_date'] == '20240603'
    assert stats['tuk_unmatched'] == 0


def test_both_matches_keep_their_own_odds():
    sack = [_sack(A, B, '20240603', 'QF', '6-4 6-4', 'Rosenheim'), _sack(A, B, '20240610', 'SF', '7-5 6-3', 'Altstadt')]
    tuk = [_tuk(A, B, '20240603', '20240607', 'QF', '6-4 6-4', 'Rosenheim', odds=1.4),
           _tuk(A, B, '20240610', '20240615', 'SF', '7-5 6-3', 'Altstadt', odds=1.6)]
    for order in (tuk, tuk[::-1]):
        by = _by(_build(sack=[dict(r) for r in sack], tuk=[dict(r) for r in order])[0])
        assert [(by[n]['PSW'], by[n]['match_date']) for n in ('Rosenheim', 'Altstadt')] == [(1.4, '20240607'),
                                                                                              (1.6, '20240615')]


def test_group_match_and_final_with_the_same_score():
    """Tour Finals: gleiches Turnier, gleiche Paarung, gleiches Ergebnis. Nur die Runde trennt beide Matches."""
    rows, _ = _build(sack=[_sack(A, B, '20241111', 'F', '6-4 6-4', 'Finals'), _sack(A, B, '20241111', 'RR', '6-4 6-4', 'Finals')],
                     tuk=[_tuk(A, B, '20241110', '20241112', 'RR', '6-4 6-4', 'Finals', odds=1.2),
                          _tuk(A, B, '20241110', '20241117', 'F', '6-4 6-4', 'Finals', odds=1.3)])
    assert {r['round']: (r['PSW'], r['match_date']) for r in rows} == {'RR': (1.2, '20241112'), 'F': (1.3, '20241117')}


def test_odds_without_their_match_are_not_attached_to_a_rematch():
    """Das Match zur Quote fehlt bei Sackmann, die Qualifikation in der Woche davor ist ein anderes."""
    rows, stats = _build(sack=[_sack(A, B, '20240506', 'Q2', '6-3 6-1', 'Rosenheim')],
                         tuk=[_tuk(A, B, '20240520', '20240521', 'R128', '6-4 2-6 6-3', 'Altstadt')])
    assert len(rows) == 1 and rows[0].get('B365W') in (None, "") and rows[0]['match_date'] == '20240506'
    assert stats['tuk_unmatched'] == 1


# Eine Abweichung ist erlaubt: Tippfehler im Spielstand, andere Rundenzählung, anderer Turniername, falscher Turnierstart
@pytest.mark.parametrize("tuk", [
    _tuk(A, B, '20240603', '20240605', 'R32', '6-4 6-2', 'Rosenheim'),
    _tuk(A, B, '20240603', '20240605', 'R16', '6-4 6-4', 'Rosenheim'),
    _tuk(A, B, '20240602', '20240605', 'R32', '6-4 6-2', 'Pokal der Sponsoren'),
    _tuk(A, B, '20240102', '20240605', 'R32', '6-4 6-4', 'Pokal der Sponsoren'),
    _tuk(B, A, '20240603', '20240605', 'R32', '4-6 4-6', 'Rosenheim'),
], ids=['Spielstand', 'Runde', 'Turniername', 'Turnierstart', 'Sieger vertauscht'])
def test_one_deviation_is_still_the_same_match(tuk):
    rows, stats = _build(sack=[_sack(A, B, '20240603', 'R32', '6-4 6-4', 'Rosenheim')], tuk=[dict(tuk)])
    assert rows[0]['match_date'] == '20240605' and rows[0]['B365W'] in (1.5, 2.6) and stats['tuk_unmatched'] == 0


def test_trailing_empty_set_after_retirement_is_the_same_score():
    assert build._same_result({'score': '7-6 RET'}, {'score': '7-6(3) 0-0 RET'}, True)
    assert not build._same_result({'score': '7-6 RET'}, {'score': 'W/O'}, True)
    assert build._same_result({'score': ''}, {'score': '6-4 6-4'}, True) is None


def test_same_source_never_merges_two_rounds_or_events():
    """TennisMyLife führt jedes Match einmal: Zwei Wochen, zufällig gleiches Ergebnis, trotzdem zwei Matches."""
    tml = [_tml(A, B, '20260907', 'F', '6-4 7-6(3)', 'Rosenheim'), _tml(A, B, '20260921', 'QF', '6-4 7-6(1)', 'Altstadt'),
           _tml(B, A, '20260921', 'Q2', '6-4 7-6(1)', 'Altstadt')]
    rows, stats = _build(tml=tml)
    assert sorted((r['tourney_name'], r['round']) for r in rows) == [('Altstadt', 'Q2'), ('Altstadt', 'QF'), ('Rosenheim', 'F')]
    assert stats['tml'] == 3 and all(r['match_date'] == r['tourney_date'] for r in rows)


def test_market_day_goes_to_the_matching_event():
    """Kalshi kennt nur Sieger, Tag und Turnier. Beide Wochen liegen im 16-Tage-Fenster der ersten."""
    sack = [_sack(A, B, '20260105', 'F', '6-4 6-4', 'Rosenheim'), _sack(A, B, '20260112', 'F', '6-3 6-3', 'Altstadt')]
    market = [_market('kalshi', A, B, '20260117', 'ATP Altstadt'), _market('polymarket', A, B, '20260110', 'Rosenheim')]
    by = _by(_build(sack=sack, market=market)[0])
    assert len(by) == 2 and (by['Rosenheim']['match_date'], by['Altstadt']['match_date']) == ('20260110', '20260117')


def test_sunday_final_belongs_to_the_old_week():
    """Zwei Wochen am selben Ort: Der Sonntag liegt näher am Montag der neuen Woche als am Start der alten."""
    sack = [_sack(A, B, '20260518', 'F', '6-4 6-4', 'M15 Altstadt', level='itf'),
            _sack(A, B, '20260525', 'QF', '6-3 6-3', 'M15 Altstadt', level='itf')]
    index = build.MatchIndex()
    for r in sack:
        index.add(r)
    for day, rnd in (('20260524', 'F'), ('20260525', 'F'), ('20260529', 'QF')):
        assert index.find(_market('kalshi', A, B, day, 'M15 Altstadt'))[0]['round'] == rnd


def test_market_rematch_after_the_known_day_is_its_own_match():
    tml = [_tml(A, B, '20260907', 'QF', '6-4 6-4', 'Rosenheim')]
    tuk = [_tuk(A, B, '20260907', '20260911', 'QF', '6-4 6-4', 'Rosenheim')]
    market = [_market('kalshi', A, B, '20260911', 'ATP Rosenheim'), _market('kalshi', A, B, '20260918', 'ATP Rosenheim')]
    rows, stats = _build(tml=tml, tuk=tuk, market=market)
    assert sorted((r['source'], r['match_date']) for r in rows) == [('kalshi', '20260918'), ('tml', '20260911')]
    assert stats['kalshi_duplicates'] == 1


def test_score_match_needs_the_same_event():
    """find_by_score (abweichender Vorname) prüft dieselben Belege: gleiches Ergebnis allein reicht nicht."""
    index = build.MatchIndex()
    index.add(_sack('Caty Beta', A, '20240603', 'QF', '6-4 6-4', 'Rosenheim'))
    assert index.find_by_score(_tuk('Catherine Beta', A, '20240603', '20240607', 'QF', '6-4 6-4', 'Rosenheim'))
    assert index.find_by_score(_tuk('Catherine Beta', A, '20240617', '20240618', 'R32', '6-4 6-4', 'Altstadt')) is None


def test_result_does_not_depend_on_hash_order():
    """
    Die Namens-Schlüssel sind Mengen. Zwei gleich gute Kandidaten, die unter verschiedenen Nachnamen einsortiert sind,
    müssen in jedem Prozess gleich entschieden werden: Der zuerst aufgenommene gewinnt.
    """
    code = """if True:
        from src.sources import build
        from tests._rows import match_row
        def row(source, name):
            return match_row(source, name, 'Bea Beta', '20260907', name, 'Stadt', round='', score='')
        index = build.MatchIndex()
        for name in ('Juan Cruz Manzano', 'Juan Martin Manzano'):
            index.add(row('kalshi', name))
        print(index.find(row('polymarket', 'Juan Cruz Martin Manzano'))[0]['winner_name'])
    """
    runs = [subprocess.Popen([sys.executable, '-c', code], stdout=subprocess.PIPE, text=True,
                             env={**os.environ, 'PYTHONHASHSEED': str(seed)}) for seed in range(6)]
    assert {p.communicate(timeout=60)[0].strip() for p in runs} == {'Juan Cruz Manzano'}


# ---------------------------------------------------------------- Zeilen ohne Sieger (src/odds, src/evaluation)

def _event(day, a=A, b=B, **kw):
    return {'source': 'odds', 'winner_name': a, 'loser_name': b, 'match_date': day, 'tourney_date': day, **kw}


def test_rows_without_result_use_the_day_not_the_player_order():
    """Vorhersagen und Quoten kennen keinen Sieger: Bei zwei Matches im Fenster gewinnt der nähere Tag."""
    index = build.MatchIndex()
    index.add(_event('20260914', _i=1))
    index.add(_event('20260916', B, A, _i=2))
    assert [index.find(_event(d))[0]['_i'] for d in ('20260914', '20260916')] == [1, 2]
    assert index.find(_event('20260916'))[1] is False


def test_odds_snapshot_finds_the_archive_match_in_the_second_week():
    """Ohne Turniername bleibt das ganze Fenster eines Grand Slams offen, ein bekannter Spieltag muss passen."""
    index = build.MatchIndex()
    index.add(_sack(A, B, '20260525', 'QF', '6-4 6-4', 'Roland Garros'))
    assert index.find(_event('20260603'))[0] is not None
    index = build.MatchIndex()
    index.add(_sack(A, B, '20260525', 'R128', '6-4 6-4', 'Roland Garros') | {'match_date': '20260526'})
    assert index.find(_event('20260603'))[0] is None


# ---------------------------------------------------------------- Falsche Quoten in der Quelle

def _priced(kalshi, polymarket, odds=(1.06, 10.0)):
    tuk = [{**_tuk(A, B, '20240601', '20240605', 'R32', '7-5 7-6', 'Rosenheim'), 'B365W': odds[0], 'B365L': odds[1],
            'PSW': None, 'PSL': None, 'AvgW': odds[0], 'AvgL': odds[1]}]
    market = [_market(v, A, B, '20240605', 'Rosenheim', winner_price=p)
              for v, p in (('kalshi', kalshi), ('polymarket', polymarket)) if p is not False]
    rows, stats = _build(sack=[_sack(A, B, '20240603', 'R32', '7-5 7-6(4)', 'Rosenheim')], tuk=tuk, market=market)
    return rows[0], stats


def test_odds_are_dropped_when_both_markets_contradict():
    row, stats = _priced(0.08, 0.09)
    assert all(row.get(c) in (None, "") for c in build.ODDS_COLUMNS)
    assert stats['odds_contradicted'] == 1
    assert stats['contradicted_odds'] == [['atp', '20240605', 'Rosenheim', A, B]]


@pytest.mark.parametrize("kalshi, polymarket", [(0.08, False), (0.08, None), (0.08, 0.9), (0.85, 0.86), (0.78, 0.78)],
                         ids=['nur ein Markt', 'ein Markt ohne Preis', 'Märkte uneinig', 'passt', 'knapp unter der Grenze'])
def test_odds_stay_without_clear_evidence(kalshi, polymarket):
    row, stats = _priced(kalshi, polymarket)
    assert row['B365W'] == 1.06 and stats['odds_contradicted'] == 0


@pytest.mark.parametrize("change, price", [
    ({}, 0.4), ({'volume': 100}, None), ({'t6h_price_a': 0.6}, None), ({'t6h_price_a': float('nan')}, None),
    ({'t1h_price_a': 0.5, 't6h_price_a': 0.5}, None)], ids=['stabil', 'dünn', 'bewegt', 'ohne 6 h', 'Platzhalter'])
def test_pre_match_price_needs_volume_and_stability(change, price):
    row = {'t1h_price_a': 0.4, 't6h_price_a': 0.42, 'volume': 90_000, **change}
    assert markets.pre_match_price(row) == price
    assert markets.pre_match_price({}) is None


def test_market_rows_carry_the_price_of_the_winner():
    import pandas as pd
    base = {'player_a': A, 'player_b': B, 'start_time_utc': pd.Timestamp('2026-09-14 10:00', tz='UTC'), 'tour': 'atp',
            'level': 'main', 'tourney': 'ATP Rosenheim', 't1h_price_a': 0.4, 't6h_price_a': 0.41, 'volume': 90_000}
    rows = markets.market_rows(pd.DataFrame([{**base, 'event_id': '1', 'winner': 'a'}, {**base, 'event_id': '2', 'winner': 'b'}]), 'kalshi')
    assert [(r['winner_name'], round(r['winner_price'], 2)) for r in rows] == [(A, 0.4), (B, 0.6)]
