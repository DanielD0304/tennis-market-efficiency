"""
Tests für Elo und Reihenfolge (synthetische Matches, kein Netz).
"""
import pandas as pd
import pytest

from src.chronology import chronological
from src.elo import compute_elo_ratings


def _m(w, l, day, **kw):
    return {'tourney_id': kw.pop('tid', 't'), 'tourney_name': kw.pop('name', 'Open'), 'surface': 'Hard',
            'tourney_date': kw.pop('tdate', day), 'match_date': day, 'match_num': kw.pop('num', 0),
            'round': kw.pop('round', 'R32'), 'winner_name': w, 'loser_name': l, 'winner_rank': 10,
            'loser_rank': 20, 'score': kw.pop('score', '6-4 6-4'), 'status': kw.pop('status', 'completed'),
            'tour': kw.pop('tour', 'atp'), **kw}


# ----------------------------------------------------------------- Elo

def test_elo_ret_weight():
    df = pd.DataFrame([_m('A', 'B', '20240101'), _m('C', 'D', '20240101', score='6-4 2-1 RET', status='RET')])
    out = compute_elo_ratings(df, ret_weight=0.5).set_index('winner_name')
    full = out.loc['A', 'winner_elo_after'] - 1500
    ret = out.loc['C', 'winner_elo_after'] - 1500
    assert full == pytest.approx(16.0)
    assert ret == pytest.approx(8.0)
    # Gewicht konfigurierbar, 1.0 = wie ein normales Match
    out = compute_elo_ratings(df, ret_weight=1.0).set_index('winner_name')
    assert out.loc['C', 'winner_elo_after'] - 1500 == pytest.approx(16.0)


def test_elo_walkover_and_score_only_retirement():
    df = pd.DataFrame([_m('A', 'B', '20240101', score='W/O', status='W/O'),
                       _m('A', 'B', '20240102', score='6-1 Ret.', status='')])
    out = compute_elo_ratings(df)
    assert out.loc[0, 'winner_elo_after'] == 1500  # W/O ändert nichts
    assert out.loc[1, 'winner_elo_after'] - 1500 == pytest.approx(8.0)


def test_elo_separate_per_tour():
    df = pd.DataFrame([_m('Murray', 'X', '20240101', tour='atp'), _m('Murray', 'Y', '20240102', tour='wta'),
                       _m('Z', 'Murray', '20240103', tour='wta')])
    out = compute_elo_ratings(df)
    # WTA-Murray startet bei 1500, obwohl ATP-Murray schon gewonnen hat
    assert out.loc[1, 'winner_elo'] == 1500
    assert out.loc[2, 'loser_elo'] == pytest.approx(1516.0)


def test_sort_by_match_date():
    # gleiche Turnierwoche, Sackmann-Nummern sagen B-C zuerst, echtes Datum sagt A-B zuerst
    rows = [_m('B', 'C', '20240105', tdate='20240101', num=1, round='R32'),
            _m('A', 'B', '20240102', tdate='20240101', num=2, round='R32')]
    df = pd.DataFrame(rows)
    assert list(chronological(df)['winner_name']) == ['A', 'B']
    out = compute_elo_ratings(df)
    assert list(out['winner_name']) == ['A', 'B']
    assert out.loc[1, 'winner_elo'] == pytest.approx(1500 - 16)  # B hat vorher gegen A verloren

    # ohne match_date: Turnierdatum, dann Runde
    rows = [_m('B', 'C', '', tdate='20240101', num=1, round='QF'),
            _m('A', 'B', '', tdate='20240101', num=2, round='R16')]
    assert list(chronological(pd.DataFrame(rows))['round']) == ['R16', 'QF']


def test_later_round_never_before_earlier_round():
    """
    Issue #76: Nur ein Teil eines Turniers hat ein echtes Datum. Die R16 ohne Datum (Turnierstart) darf nicht vor die
    R32 mit echtem Datum sortieren, sonst kennt die R32 das Ergebnis der R16.
    """
    from src.chronology import match_dates
    rows = [_m('A', 'B', '20240103', tdate='20240101', num=1, round='R32'),      # echtes Datum
            _m('C', 'D', '20240104', tdate='20240101', num=2, round='R32'),      # dieselbe Runde, später
            _m('A', 'C', '', tdate='20240101', num=3, round='R16'),              # nur Turnierstart
            _m('A', 'E', '20240102', tdate='20240101', num=4, round='QF'),       # widerspricht der R32 von A
            _m('X', 'Y', '', tdate='20240101', num=5, round='R16', tid='u'),     # anderes Turnier
            _m('P', 'Q', '20240102', tdate='20240101', num=6, round=None),       # ohne Runde (Markt)
            _m('F', 'G', '20240110', tdate='20240101', num=7, round='Q1')]       # Ausreißer bei anderen Spielern
    df = pd.DataFrame(rows)
    dates = match_dates(df).dt.strftime('%Y%m%d').tolist()
    # A-B: das echte Datum nach dem QF von A ist ein Datenfehler und sinkt auf den 2.; R16 und QF frühestens am Tag der
    # früheren Runden ihrer Spieler (C spielte am 4.); anderes Turnier, Markt-Zeile und der Ausreißer bei F und G
    # (andere Spieler) bleiben, wie sie sind
    assert dates == ['20240102', '20240104', '20240104', '20240104', '20240101', '20240102', '20240110']
    order = [f"{w}-{l}" for w, l in zip(*chronological(df)[['winner_name', 'loser_name']].T.to_numpy())]
    assert order.index('A-B') < order.index('C-D') < order.index('A-C') < order.index('A-E')

    out = compute_elo_ratings(df)
    r16 = out[(out['winner_name'] == 'A') & (out['loser_name'] == 'C')].iloc[0]
    assert r16['winner_elo'] == pytest.approx(1516)  # A hat vorher nur die R32 gewonnen, nicht das QF
