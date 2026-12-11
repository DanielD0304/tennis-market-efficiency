"""
Kalshi: Tennis-Match-Märkte über die öffentliche Market-Data-API (ohne Login), hier nur das, was die Historie
(odds/history.load_kalshi) braucht. Die Live-Abfragen (offene Events, Auflösung einzelner Märkte für das
Paper-Trading) liegen seit #94 auf dem Tag betting-frozen.

Ein Match ist ein Event (z.B. KXATPMATCH-26OCT25MEDBAS) mit je einem Ja/Nein-Markt pro Spieler
(…-MED, …-BAS). Die Startzeit steht nicht am Markt (occurrence_datetime ist das erwartete Ende),
sondern an den Milestones (type 'tennis_tournament_singles', start_date).
Matches laufen in den Serien KXATPMATCH, KXWTAMATCH, KXATPCHALLENGERMATCH, KXWTACHALLENGERMATCH,
KXITFMATCH (ITF Herren) und KXITFWMATCH (ITF Damen), bis Mitte 2025 zum Teil in Turnier-Serien
(KXATPMIA, KXWTAMAD, ...); die Historie geht deshalb über die Milestones.
"""
from .schema import utc

VENUE = 'kalshi'
API = "https://api.elections.kalshi.com/trade-api/v2"
MILESTONE_TOURS = {
    'ATP': ('atp', 'main'),
    'WTA': ('wta', 'main'),
    'ATP Challenger': ('atp', 'challenger'),
    'WTA Challenger': ('wta', 'challenger'),
}


def _fp(market, key):
    for k in (f'{key}_fp', key):
        try:
            return float(market[k])
        except (KeyError, TypeError, ValueError):
            continue
    return None


def tour_level(milestone):
    """Milestone -> (tour, level). ITF über das Geschlecht, Davis Cup u.ä. -> (None, None)."""
    details = milestone.get('details') or {}
    tour = details.get('tour')
    if tour in MILESTONE_TOURS:
        return MILESTONE_TOURS[tour]
    if tour == 'ITF':
        return {'men': 'atp', 'women': 'wta'}.get(details.get('gender')), 'itf'
    return None, None


def event_ticker(milestone):
    details = milestone.get('details') or {}
    return details.get('main_game_event_ticker') or (milestone.get('primary_event_tickers') or [None])[0]


def order_markets(markets, milestone=None):
    """Die zwei Spieler-Märkte in der Reihenfolge first/second competitor (sonst wie geliefert)."""
    markets = [m for m in markets if m.get('yes_sub_title')]
    first = ((milestone or {}).get('details') or {}).get('first_competitor_id')
    if first:
        markets.sort(key=lambda m: (m.get('custom_strike') or {}).get('tennis_competitor') != first)
    return markets[:2]


def winner_of(market_a):
    """Ergebnis aus Sicht von Spieler A: 'a', 'b' oder None (fairer Preis bei Absage/W/O)."""
    return {'yes': 'a', 'no': 'b'}.get(market_a.get('result'))


def paginate(client, path, key, params, max_pages=1000):
    params = dict(params)
    for _ in range(max_pages):
        page = client.get_json(f"{API}{path}", params)
        items = page.get(key) or []
        yield from items
        cursor = page.get('cursor')
        if not cursor or not items:
            return
        params['cursor'] = cursor


def milestones(client, since, until=None):
    """Alle Einzel-Milestones mit start_date >= since (datetime)."""
    params = {'type': 'tennis_tournament_singles', 'limit': 500,
              'minimum_start_date': since.strftime('%Y-%m-%dT%H:%M:%SZ')}
    out = paginate(client, "/milestones", 'milestones', params)
    if until is None:
        return list(out)
    return [m for m in out if utc(m['start_date']) <= until]
