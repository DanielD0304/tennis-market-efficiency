"""
Tests für src/odds (ohne Netzwerk).

Die Fixtures in tests/fixtures/odds/ sind echte, gekürzte Antworten von Polymarket (Gamma/CLOB) und
Kalshi vom 25.10.2026, die ITF-Fixtures (*_itf*) vom 29.10.2026. Die Tests der Live-Abfragen (Collector, Odds API,
Soft-Books, offene Märkte, Auflösung einzelner Märkte) liegen mit dem Code auf dem Tag betting-frozen (#94).
"""
import json
import math
import os
from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

from src.evaluation.predictors import power_fair
from src.odds import history, kalshi, matching, polymarket, report
from src.odds.schema import (Snapshot, append_snapshots, average_price, dump_levels, fill, load_levels, load_snapshots, mid,
                             odds_to_price, price_to_odds, to_decimal, to_frame, utc, validate)

FIXTURES = os.path.join(os.path.dirname(__file__), "fixtures", "odds")
TS = datetime(2026, 10, 25, 14, 30, tzinfo=timezone.utc)


def fixture(name):
    with open(os.path.join(FIXTURES, name), encoding="utf-8") as f:
        return json.load(f)


def snap(**kw):
    base = dict(ts_utc=TS, venue='polymarket', event_id='1', player_a='Daniil Medvedev', player_b='Jannik Sinner',
                price_a=0.4, price_b=0.6, price_type='probability', tour='atp')
    return Snapshot(**{**base, **kw})


# ------------------------------------------------------------ Preis <-> Quote

def test_price_odds_conversion():
    assert price_to_odds(0.5) == 2.0
    assert price_to_odds(0.25) == 4.0
    assert price_to_odds(0) is None and price_to_odds(None) is None and price_to_odds(1.5) is None
    assert odds_to_price(2.0) == 0.5
    assert odds_to_price(1.0) is None
    assert to_decimal(1.85, 'decimal') == 1.85 and to_decimal(0.8, 'probability') == 1.25
    assert mid(0.62, 0.63) == pytest.approx(0.625)
    assert mid(0.0, 1.0) is None and mid(None, 0.5) is None


def test_average_price_walks_the_book():
    levels = [(0.40, 5.0), (0.50, 20.0), (0.90, 10.0)]  # 2 USD, 10 USD, 9 USD: 21 USD im Buch
    assert average_price(levels, 1.0) == pytest.approx(0.40)
    assert average_price(levels, 2.0) == pytest.approx(0.40)  # genau das erste Level
    assert average_price(levels, 7.0) == pytest.approx(7 / (5 + 5 / 0.50))
    assert average_price(levels, 12.0) == pytest.approx(12 / 25)  # die ersten beiden Level
    assert average_price(levels, 16.0) == pytest.approx(16 / (25 + 4 / 0.90))
    assert average_price(levels, 21.0) == pytest.approx(21 / 35)  # das ganze Buch
    assert average_price(levels, 21.01) is None and average_price([], 1.0) is None
    assert average_price(levels, 0.0) == 0.40


def test_fill_charges_each_level_its_own_fee():
    """Die Gebühr hängt am Preis des Levels und steckt im Einsatz, der Preis ohne Gebühr bleibt der des Buchs."""
    levels = [(0.20, 100.0), (0.80, 100.0)]
    cost = lambda price: price + 0.05 * price * (1 - price)
    assert fill(levels, 10.0) == (pytest.approx(0.20), pytest.approx(0.20))  # ohne cost: beide Preise gleich
    assert fill(levels, 20.8, cost) == (pytest.approx(0.20), pytest.approx(0.208))  # genau das erste Level
    price, with_fee = fill(levels, 101.6, cost)  # 200 Anteile, 100 USD und 1,60 USD Gebühr
    assert (price, with_fee) == (pytest.approx(0.50), pytest.approx(101.6 / 200))
    assert with_fee < cost(price)  # am Durchschnittspreis gerechnet wäre die Gebühr 2,50 USD
    assert fill(levels, 101.61, cost) is None
    assert fill(levels, 0.0, cost) == (0.20, pytest.approx(0.208))


def test_old_snapshot_files_have_no_fee_rate(tmp_path):
    """Tagesdateien von vor der Spalte laden weiter, neue Snapshots hängen sich dahinter."""
    root = str(tmp_path / 'snaps')
    os.makedirs(root)
    to_frame([snap()]).drop(columns=['fee_rate']).to_parquet(os.path.join(root, f"{TS:%Y-%m-%d}.parquet"), index=False)
    assert load_snapshots(root=root)['fee_rate'].isna().all()
    append_snapshots([snap(event_id='2', fee_rate=0.05)], root)
    assert list(load_snapshots(root=root).sort_values('event_id')['fee_rate'].fillna(-1)) == [-1, 0.05]


def test_levels_round_trip():
    levels = [(0.24, 5.0), (0.25, 1234.56)]
    assert load_levels(dump_levels(levels)) == [[0.24, 5.0], [0.25, 1234.56]]
    assert dump_levels([]) is None
    assert load_levels(None) == [] and load_levels(float('nan')) == []


def test_snapshot_derives_odds():
    s = snap(price_a=0.8, price_b=0.25)
    assert s.odds_a == pytest.approx(1.25) and s.odds_b == pytest.approx(4.0)
    s = snap(price_a=1.6, price_b=2.45, price_type='decimal')
    assert (s.odds_a, s.odds_b) == (1.6, 2.45)


def test_utc_parsing():
    assert utc("2026-10-25 13:00:00+00") == datetime(2026, 10, 25, 13, tzinfo=timezone.utc)
    assert utc("2026-10-25T13:00:00Z") == datetime(2026, 10, 25, 13, tzinfo=timezone.utc)
    assert utc(0) == datetime(1970, 1, 1, tzinfo=timezone.utc)
    assert utc(None) is None


# ------------------------------------------------------------- Validierung

@pytest.mark.parametrize("change", [
    {'ts_utc': datetime(2026, 10, 25)},  # ohne Zeitzone
    {'player_b': 'Daniil Medvedev'},
    {'player_a': ''},
    {'price_a': 1.4},  # Wahrscheinlichkeit > 1
    {'price_type': 'decimal', 'price_a': 0.9, 'price_b': 1.9},  # Quote <= 1
    {'price_type': 'american'},
    {'tour': 'itf'},
    {'price_a': None, 'price_b': None},
])
def test_validate_rejects(change):
    with pytest.raises(ValueError):
        validate(snap(**change))


def test_validate_accepts_missing_side():
    assert validate(snap(price_b=None)).price_a == 0.4


# --------------------------------------------------------- Append / Laden

def test_append_and_load(tmp_path):
    root = str(tmp_path)
    day2 = TS + timedelta(days=1)
    assert append_snapshots([snap(), snap(event_id='2', venue='kalshi')], root) == 2
    assert append_snapshots([snap(ts_utc=TS + timedelta(minutes=20)), snap(ts_utc=day2)], root) == 2
    assert sorted(os.listdir(root)) == ['2026-10-25.parquet', '2026-10-26.parquet']

    df = load_snapshots(root=root)
    assert len(df) == 4 and df['ts_utc'].is_monotonic_increasing
    assert str(df['ts_utc'].dt.tz) == 'UTC'
    assert df['odds_a'].iloc[0] == pytest.approx(2.5)
    assert len(load_snapshots('2026-10-25', '2026-10-25', root)) == 3
    assert len(load_snapshots(start='2026-10-26', root=root)) == 1
    assert list(load_snapshots(root=root, venues=['kalshi'])['event_id']) == ['2']
    assert load_snapshots(root=str(tmp_path / 'leer')).empty


def test_append_rejects_invalid(tmp_path):
    with pytest.raises(ValueError):
        append_snapshots([snap(price_a=2.0)], str(tmp_path))
    assert append_snapshots([], str(tmp_path)) == 0


def test_old_parquet_files_without_depth_stay_readable(tmp_path):
    """Tagesdateien von vor der Tiefe: Laden geht, auch gemischt mit neuen Dateien, Anhängen behält die alten Zeilen."""
    root = str(tmp_path)
    book = dump_levels([(0.41, 5.0), (0.42, 100.0)])
    old = to_frame([snap(best_bid_a=0.39, best_ask_a=0.41), snap(event_id='2', best_ask_a=0.43)])
    old.drop(columns=['asks_a', 'asks_b']).to_parquet(os.path.join(root, '2026-10-25.parquet'), index=False)

    df = load_snapshots(root=root)
    assert len(df) == 2 and df['asks_a'].isna().all() and df['asks_b'].isna().all()
    assert list(df['best_ask_a']) == [0.41, 0.43]
    assert all(v is None for v in df['asks_a'])  # wie alle Textspalten: fehlend ist None, nicht NaN
    assert load_levels(df['asks_a'].iloc[0]) == []

    # dieselbe Tagesdatei (alte Zeilen + neue mit Tiefe) und eine neue Datei
    assert append_snapshots([snap(event_id='3', ts_utc=TS + timedelta(minutes=30), asks_a=book, asks_b=book)], root) == 1
    assert append_snapshots([snap(event_id='4', ts_utc=TS + timedelta(days=1), asks_a=book)], root) == 1
    df = load_snapshots(root=root)
    assert list(df['event_id']) == ['1', '2', '3', '4']
    assert [load_levels(v) for v in df['asks_a']] == [[], [], [[0.41, 5.0], [0.42, 100.0]], [[0.41, 5.0], [0.42, 100.0]]]
    assert list(df['best_ask_a'])[:2] == [0.41, 0.43]
    assert load_snapshots('2026-10-26', root=root)['asks_b'].iloc[0] is None


# ---------------------------------------------------------------- Polymarket

def test_polymarket_closed_markets():
    markets = fixture('polymarket_markets_closed.json')['markets']
    events = [{**m['events'][0], 'markets': [m]} for m in markets]
    infos = [polymarket.match_info(e) for e in events]
    by_q = {m['question']: i for m, i in zip(markets, infos)}
    assert by_q['Hangzhou Open: Francisco Cabral / Lucas Miedler vs Ariel Behar / Joran Vliegen'] is None  # Doppel
    cazaux = by_q['Hangzhou Open: Arthur Cazaux vs Matteo Arnaldi']
    # alte Märkte haben nur Nachnamen als Outcomes, die vollen Namen kommen aus dem Titel
    assert (cazaux['player_a'], cazaux['player_b']) == ('Arthur Cazaux', 'Matteo Arnaldi')
    assert cazaux['winner'] == 'a' and cazaux['tour'] == 'atp' and cazaux['closed']
    assert by_q['Hangzhou Open: Adam Walton vs Sebastian Korda']['winner'] == 'b'


def test_polymarket_winner_void():
    market = {'closed': True, 'outcomePrices': '["0.5", "0.5"]'}
    assert polymarket.winner_of(market) is None
    assert polymarket.winner_of({'closed': False, 'outcomePrices': '["1", "0"]'}) is None


def test_polymarket_skips_futures():
    event = {'title': 'US Open Winner (M)', 'markets': [
        {'id': '1', 'question': 'Will Sinner win the US Open?', 'outcomes': '["Yes", "No"]'}]}
    assert polymarket.match_market(event) is None


# -------------------------------------------------------------------- Kalshi

def test_kalshi_tour_level():
    assert kalshi.tour_level({'details': {'tour': 'WTA Challenger'}}) == ('wta', 'challenger')
    assert kalshi.tour_level({'details': {'tour': 'ITF', 'gender': 'women'}}) == ('wta', 'itf')
    assert kalshi.tour_level({'details': {'tour': 'Davis Cup'}}) == (None, None)


def test_kalshi_winner():
    markets = fixture('kalshi_markets_historical.json')['markets']
    assert kalshi.winner_of(markets[0]) == 'b'  # Van Assche verliert gegen Kovacevic
    assert kalshi.winner_of(markets[1]) == 'a'
    assert kalshi.winner_of({'result': 'scalar'}) is None


def test_kalshi_order_follows_first_competitor():
    """load_kalshi ordnet die Märkte nach dem first competitor des Milestones, ohne ihn wie geliefert."""
    a, b = fixture('kalshi_markets_historical.json')['markets']
    milestone = {'details': {'first_competitor_id': b['custom_strike']['tennis_competitor']}}
    assert [m['yes_sub_title'] for m in kalshi.order_markets([a, b], milestone)] == [
        'Aleksandar Kovacevic', 'Luca Van Assche']
    assert [m['yes_sub_title'] for m in kalshi.order_markets([a, b])] == ['Luca Van Assche', 'Aleksandar Kovacevic']
    assert kalshi.order_markets([a, {'ticker': 'ohne-spieler'}, b], {}) == [a, b]


def test_kalshi_milestones_tour_level_and_event():
    """Echte Milestones (ATP und ITF Herren/Damen): Tour, Level und Match-Event, wie load_kalshi sie braucht."""
    stones = fixture('kalshi_milestones.json')['milestones'] + fixture('kalshi_milestones_itf.json')['milestones']
    assert [kalshi.tour_level(m) for m in stones] == [('atp', 'main'), ('atp', 'itf'), ('wta', 'itf')]
    assert [kalshi.event_ticker(m) for m in stones] == [
        'KXATPMATCH-26OCT25BERETC', 'KXITFMATCH-26OCT28COVDEL', 'KXITFWMATCH-26OCT29CHAKOZ']


def test_kalshi_milestones_paginate_and_cut():
    """milestones folgt dem Cursor und schneidet bei until ab (load_kalshi: nur abgerechnete Matches)."""
    pages = [{'milestones': fixture('kalshi_milestones_itf.json')['milestones'], 'cursor': 'next'},
             fixture('kalshi_milestones.json') | {'cursor': ''}]
    calls = []

    class Client:
        def get_json(self, url, params=None):
            calls.append(dict(params))
            return pages[len(calls) - 1]

    since = datetime(2026, 10, 1, tzinfo=timezone.utc)
    assert len(kalshi.milestones(Client(), since)) == 3
    assert calls[0]['minimum_start_date'] == '2026-10-01T00:00:00Z' and calls[1]['cursor'] == 'next'
    calls.clear()
    cut = kalshi.milestones(Client(), since, until=datetime(2026, 10, 29, 23, 30, tzinfo=timezone.utc))
    # ITF Herren startet erst am 30.10. 17:30 und fällt weg
    assert [kalshi.event_ticker(m) for m in cut] == ['KXITFWMATCH-26OCT29CHAKOZ', 'KXATPMATCH-26OCT25BERETC']


# ----------------------------------------------------------- Closing-Ableitung

def test_opening_closing_uses_last_price_before_start():
    start = datetime(2026, 10, 25, 12, tzinfo=timezone.utc)
    pts = [(start - timedelta(hours=5), 0.40, None, None), (start - timedelta(minutes=10), 0.55, 0.54, 0.56),
           (start, 0.57, None, None), (start + timedelta(minutes=10), 0.90, None, None),
           (start - timedelta(hours=2), 0.45, None, None), (start - timedelta(hours=1), None, None, None)]
    oc = history.opening_closing(pts, start)
    assert oc['open_price_a'] == 0.40 and oc['open_ts'] == start - timedelta(hours=5)
    assert oc['close_price_a'] == 0.57 and oc['close_ts'] == start  # genau zum Start zählt noch
    assert oc['close_1h_price_a'] == 0.45  # letzter Preis mindestens 1 h vorher
    assert oc['n_points'] == 4
    assert history.opening_closing([(start + timedelta(minutes=1), 0.5, None, None)], start) is None


def test_polymarket_history_row():
    h = fixture('polymarket_prices_history.json')
    market = next(m for m in fixture('polymarket_markets_closed.json')['markets'] if m['id'] == h['_market'])
    info = polymarket.match_info({**market['events'][0], 'markets': [market]})
    row = history.polymarket_row(info, h, TS)
    start = utc(h['_gameStartTime'])
    last_before = max((p for p in h['history'] if p['t'] <= start.timestamp()), key=lambda p: p['t'])
    assert row['close_price_a'] == last_before['p'] and row['close_ts'] <= start
    assert row['winner'] == 'a' and row['venue'] == 'polymarket'


@pytest.mark.parametrize("name", ['kalshi_candles_historical.json', 'kalshi_candles_live.json'])
def test_kalshi_candles_closing(name):
    c = fixture(name)
    start = utc(c['_start'])
    points = history.kalshi_points(c)
    assert all(p[1] is None or 0 <= p[1] <= 1 for p in points)
    oc = history.opening_closing([p[:4] for p in points], start)
    last = max((p for p in points if p[0] <= start), key=lambda p: p[0])
    assert oc['close_ts'] == last[0] <= start
    assert oc['close_price_a'] == pytest.approx(mid(oc['close_bid_a'], oc['close_ask_a']))


def test_kalshi_history_row():
    a, b = fixture('kalshi_markets_historical.json')['markets']
    candles = fixture('kalshi_candles_historical.json')
    milestone = {'start_date': candles['_start'], 'details': {'tour': 'ATP', 'tournament_name': 'US Open'}}
    row = history.kalshi_row(a['event_ticker'], milestone, a, b, candles, TS)
    assert row['player_a'] == 'Luca Van Assche' and row['winner'] == 'b'
    assert row['level'] == 'main' and row['close_ts'] <= utc(candles['_start'])
    assert row['volume'] == pytest.approx(1467993.09 + 639984.01)


def test_save_history_dedupes(tmp_path):
    row = {c: None for c in history.COLUMNS}
    row.update(venue='kalshi', event_id='E1', start_time_utc=TS, close_price_a=0.4, n_points=3, winner='a')
    history.save_history('kalshi', [row], str(tmp_path))
    df = history.save_history('kalshi', [{**row, 'close_price_a': 0.5}], str(tmp_path))
    assert len(df) == 1 and df['close_price_a'].iloc[0] == 0.5


# ------------------------------------------------------------------- Matching

MATCHES = [
    {'source': 'sackmann', 'tourney_date': '20261019', 'match_date': '', 'tourney_name': 'Vienna',
     'winner_name': 'Matteo Berrettini', 'loser_name': 'Tomas Martin Etcheverry', 'status': 'completed'},
    {'source': 'espn', 'tourney_date': '20261019', 'match_date': '20261025', 'tourney_name': 'Basel',
     'winner_name': 'Arthur Rinderknech', 'loser_name': 'Jerome Kym', 'status': 'completed',
     'PSW': '1.50', 'PSL': '2.70', 'AvgW': '1.45', 'AvgL': '2.60'},
    {'source': 'espn', 'tourney_date': '20261019', 'match_date': '20261025', 'tourney_name': 'Basel',
     'winner_name': 'Felix Auger-Aliassime', 'loser_name': 'Juan Manuel Cerundolo', 'status': 'RET'},
]


def test_link_matches_name_variants_and_swap():
    df = pd.DataFrame([
        # Kalshi-Schreibweise, gleiche Reihenfolge
        {'venue': 'kalshi', 'event_id': 'K1', 'player_a': 'Matteo Berrettini', 'player_b': 'Tomas Martin Etcheverry',
         'start_time_utc': utc('2026-10-21T12:00:00Z')},
        # vertauschte Seiten, Soft-Book-Schreibweise ohne Startzeit -> ts_utc
        {'venue': 'tipico', 'event_id': 'T1', 'player_a': 'Kym, J.', 'player_b': 'Rinderknech, A.',
         'start_time_utc': None, 'ts_utc': utc('2026-10-25T09:00:00Z')},
        # Kurzform mit Bindestrich und Doppelnachname
        {'venue': 'bwin', 'event_id': 'B1', 'player_a': 'F. Auger-Aliassime CAN', 'player_b': 'J.M. Cerundolo ARG',
         'start_time_utc': utc('2026-10-24T18:00:00Z')},
        # anderer Tag (außerhalb des Fensters) und unbekannter Spieler
        {'venue': 'kalshi', 'event_id': 'K2', 'player_a': 'Arthur Rinderknech', 'player_b': 'Jerome Kym',
         'start_time_utc': utc('2026-10-10T12:00:00Z')},
        {'venue': 'kalshi', 'event_id': 'K3', 'player_a': 'Nobody Known', 'player_b': 'Jerome Kym',
         'start_time_utc': utc('2026-10-25T12:00:00Z')},
    ])
    linked = matching.link_matches(df, MATCHES)
    assert list(linked['match_found']) == [True, True, True, False, False]
    assert list(linked['a_won'][:3]) == [True, False, True]
    assert linked['match_status'].iloc[2] == 'RET'
    # Pinnacle-Quote aus Sicht von A: Tipico hat Kym (Verlierer) als A
    assert (linked['ps_a'].iloc[1], linked['ps_b'].iloc[1]) == (2.70, 1.50)
    assert pd.isna(linked['ps_a'].iloc[0])

    rate = matching.match_rate(df, MATCHES).set_index('venue')
    assert rate.loc['kalshi', 'n'] == 3 and rate.loc['kalshi', 'matched'] == 1
    assert rate.loc['bwin', 'rate'] == 1.0


def test_pair_venues_across_markets():
    pm = pd.DataFrame([{'event_id': 'P1', 'player_a': 'Jerome Kym', 'player_b': 'Arthur Rinderknech',
                        'start_time_utc': utc('2026-10-25T11:05:00Z')},
                       {'event_id': 'P2', 'player_a': 'Leylah Fernandez', 'player_b': 'Himeno Sakatsume',
                        'start_time_utc': utc('2026-10-27T02:00:00Z')}])
    ks = pd.DataFrame([{'event_id': 'K1', 'player_a': 'Arthur Rinderknech', 'player_b': 'Jerome Kym',
                        'start_time_utc': utc('2026-10-25T11:00:00Z')}])
    pairs = matching.pair_venues(pm, ks)
    assert pairs.to_dict('records') == [{'left_event_id': 'P1', 'right_event_id': 'K1', 'same_order': False}]


# --------------------------------------------------------------------- Report

def test_report_on_small_history(tmp_path):
    rows = []
    for i in range(40):
        p = 0.2 + 0.6 * (i % 10) / 9
        tag = chr(97 + i // 26) + chr(97 + i % 26)  # Ziffern zählen im Namensvergleich nicht
        for venue in ('polymarket', 'kalshi'):
            rows.append({c: None for c in history.COLUMNS} | {
                'venue': venue, 'event_id': f'{venue}{i}', 'player_a': f'Anton Alpha{tag}',
                'player_b': f'Bert Beta{tag}', 'start_time_utc': TS + timedelta(days=i), 'tour': 'atp',
                'close_price_a': p, 'open_price_a': 0.5, 'close_1h_price_a': p, 'volume': 100.0,
                'n_points': 5, 'winner': 'a' if i % 3 else 'b'})
    for venue in ('polymarket', 'kalshi'):
        history.save_history(venue, [r for r in rows if r['venue'] == venue], str(tmp_path))
    out = report.report(history_root=str(tmp_path), snapshot_root=str(tmp_path / 's'), matches=[],
                        log=lambda *_: None)
    closing = out['polymarket'].set_index(['gruppe', 'preis']).loc[('polymarket gesamt', 'closing')]
    assert closing['n'] == 40 and 0 < closing['log_loss'] < 2
    assert out['head_to_head'].attrs['ergebnis_gleich'] == 1.0


def test_vs_pinnacle():
    rows = []
    for i, (price, winner) in enumerate([(0.30, 'b'), (0.40, 'a'), (0.35, 'b')]):
        rows.append({c: None for c in history.COLUMNS} | {
            'venue': 'kalshi', 'event_id': f'K{i}', 'player_a': 'Jerome Kym', 'player_b': 'Arthur Rinderknech',
            'start_time_utc': utc('2026-10-25T11:00:00Z'), 'close_price_a': price, 'close_1h_price_a': price,
            'close_bid_a': price - 0.01, 'close_ask_a': price + 0.01, 'winner': winner})
    df = pd.DataFrame(rows)
    df['close_bid_a'] = df['close_bid_a'].astype(float)
    df['close_ask_a'] = df['close_ask_a'].astype(float)
    r = report.vs_pinnacle(df, 'kalshi', MATCHES)
    # Zeile K1 (Kym gewinnt laut Markt, laut matches.csv aber Rinderknech) fällt raus
    assert r['n'] == 2
    p_pin = float(power_fair(2.7, 1.5))  # ohne Marge nach Power, wie im Backtest
    assert r['mittel_abs_dp'] == pytest.approx((abs(0.30 - p_pin) + abs(0.35 - p_pin)) / 2)
    assert r['ll_bench'] == pytest.approx(-math.log(1 - p_pin))
    # Pinnacle fair für Kym: 0.349. K0: Ask 0.31 + Fee 0.02 = 0.33 -> Edge +5,8 %, Kym verliert -> -100 %.
    # K2: Ask 0.36 + 0.02 = 0.38 zu teuer, Rinderknech 1 - 0.34 + 0.02 = 0.68 > 0.651 auch -> keine Wette
    assert r['wetten'] == 1 and r['yield_flat'] == -1.0
    assert r['edge_mittel'] == pytest.approx(p_pin / 0.33 - 1)
    assert report.vs_pinnacle(df, 'kalshi', []) is None
    avg = report.vs_pinnacle(df, 'kalshi', MATCHES, bench='avg')
    assert avg['gegen'] == 'avg' and avg['ll_bench'] == pytest.approx(-math.log(1 - power_fair(2.6, 1.45)))


def test_polymarket_itf_tour_and_level():
    m = {'id': '9', 'question': 'W15 Monastir: Lan Mi vs Elza Tomase', 'sportsMarketType': 'moneyline',
         'outcomes': '["Lan Mi", "Elza Tomase"]', 'outcomePrices': '["1", "0"]', 'clobTokenIds': '["1", "2"]',
         'closed': True, 'gameStartTime': '2026-09-30 10:30:00+00'}
    info = polymarket.match_info({'slug': 'itf-mi1-tomase-2026-09-30', 'title': m['question'], 'markets': [m]})
    assert (info['tour'], info['level']) == ('wta', 'itf')
    assert (info['player_a'], info['winner'], info['closed']) == ('Lan Mi', 'a', True)


def test_report_drops_stale_closing():
    start = utc('2026-10-25T12:00:00Z')
    df = pd.DataFrame([{'winner': 'a', 'close_price_a': 0.6, 'start_time_utc': start,
                        'close_ts': start - timedelta(minutes=10), 'volume': 1.0},
                       # Markt schon Stunden vor der (verschobenen) Startzeit aufgelöst
                       {'winner': 'a', 'close_price_a': 0.99, 'start_time_utc': start,
                        'close_ts': start - timedelta(hours=9), 'volume': 1.0}])
    assert list(report.evaluable(df)['close_price_a']) == [0.6]
