"""
Polymarket und Kalshi als Ergebnisquelle: abgerechnete Match-Märkte (data/odds/history/{venue}.parquet,
siehe src/odds/history.py) werden zu Matches im Schema von data/matches.csv.

Wozu: Das Sackmann-Archiv endet am 01.06.2026, ESPN deckt nur die Haupttour ab (keine Challenger, kein
ITF). Für Challenger und ITF reichen Elo und Form so trotzdem bis heute.

Grenzen (in den Daten gekennzeichnet über source='polymarket' bzw. 'kalshi'):
- Sieger aus der Markt-Auflösung, Spieler aus dem Markt. Kein Score, kein Ranking, keine Stats.
- Eine Aufgabe (RET) ist im Markt nicht erkennbar: Beide Venues zahlen den Spieler aus, der weiterkommt.
  status bleibt deshalb 'completed'. Märkte mit 50-50-Auflösung (Absage, W/O) fehlen ganz.
- Datum ist die geplante Startzeit der Venue (UTC).
Duplikate (dasselbe Match bei beiden Venues oder schon aus Sackmann/ESPN bekannt) erkennt build.py über
build.MatchIndex, dieses Modul liefert nur die Rohzeilen.
"""
import os
import re

from .common import DATA_DIR, yyyymmdd

HISTORY_DIR = os.path.join(DATA_DIR, "odds", "history")
VENUES = ('kalshi', 'polymarket')  # Reihenfolge = Priorität bei Duplikaten
# Sackmann-Code für tourney_level je Level (Haupttour: aus dem Turniernamen, siehe build.py)
LEVEL_CODES = {'challenger': 'C', 'itf': 'ITF'}
JUNIOR = re.compile(r'\b(?:juniors?|boys|girls|u[- ]?1[2468])\b', re.I)
DOUBLES = re.compile(r'\b(?:doubles?|mixed)\b', re.I)
SHOW = re.compile(r'\b(?:exhibitions?|show(?:match)?s?|six kings slam|laver cup|ultimate tennis showdown|uts)\b', re.I)
TEAM = re.compile(r'[/&+]')


# Ein Preis zählt nur als Beleg, wenn genug gehandelt wurde und er sich in den Stunden vor Beginn kaum bewegt hat
MIN_VOLUME, MAX_MOVE = 50_000, 0.05


def pre_match_price(r):
    """
    Preis von player_a eine Stunde vor Beginn, None ohne belastbaren Preis (zu wenig Umsatz, kein Preis sechs Stunden
    vorher oder Bewegung über MAX_MOVE, 0,5 = Platzhalter eines leeren Orderbuchs). Nur zur Prüfung der Quoten in build.py.
    """
    late, early, volume = (r.get(c) for c in ('t1h_price_a', 't6h_price_a', 'volume'))
    if any(v is None or v != v for v in (late, early, volume)):
        return None
    ok = volume >= MIN_VOLUME and abs(late - early) <= MAX_MOVE and 0 < late < 1 and late != 0.5
    return float(late) if ok else None


def pro_singles(tourney, a, b):
    """Keine Rundentitel wie 'Next Gen' oder 'Qualifying' pauschal aussortieren."""
    return (not any(pattern.search(str(tourney)) for pattern in (JUNIOR, DOUBLES, SHOW)) and
            all(isinstance(n, str) and n.strip() and not TEAM.search(n) for n in (a, b)))


def market_rows(df, venue, tour_index=None):
    """DataFrame der Historie einer Venue -> Liste von Match-Dicts (nur Märkte mit Sieger und Tour)."""
    rows = []
    if df.empty:
        return rows
    for r in df.dropna(subset=['start_time_utc', 'winner']).to_dict('records'):
        if r.get('winner') not in ('a', 'b') or not r.get('start_time_utc'):
            continue
        if not pro_singles(r.get('tourney'), r.get('player_a'), r.get('player_b')):
            continue
        a, b = r['player_a'].strip(), r['player_b'].strip()
        if a == b:
            continue
        winner, loser = (a, b) if r['winner'] == 'a' else (b, a)
        day = yyyymmdd(r['start_time_utc'])
        level = r.get('level')
        tour = r.get('tour')
        if tour not in ('atp', 'wta') and venue == 'polymarket' and level == 'itf' and tour_index:
            tour = tour_index.resolve(a, b, day)
        if tour not in ('atp', 'wta'):
            continue
        if not isinstance(level, str) or not level:
            level = None  # auch NaN aus dem Parquet: build.py bestimmt das Level über den Turniernamen
        price = pre_match_price(r)
        rows.append({
            'tour': tour, 'level': level, 'tourney_id': f"{venue}-{r.get('tourney') or day}",
            'tourney_name': r.get('tourney') or '', 'tourney_level': LEVEL_CODES.get(level, ''),
            'tourney_date': day, 'match_date': day, 'round': '', 'best_of': 3,
            'winner_name': winner, 'loser_name': loser, 'score': '', 'status': 'completed',
            'source': venue, 'market_id': str(r['event_id']),
            'winner_price': price if price is None or r['winner'] == 'a' else 1 - price,
        })
    return rows


def load(levels=('main', 'challenger', 'itf'), root=HISTORY_DIR, venues=VENUES, log=print, tour_index=None):
    """Alle Markt-Matches der Level aus den Historie-Dateien. Ohne pandas oder Dateien: leere Liste."""
    try:
        import pandas as pd
    except ImportError:
        return []
    out = []
    for venue in venues:
        path = os.path.join(root, f"{venue}.parquet")
        if not os.path.exists(path):
            continue
        rows = [r for r in market_rows(pd.read_parquet(path), venue, tour_index)
                if r['level'] is None or r['level'] in levels]
        log(f"  {venue}: {len(rows)} abgerechnete Matches mit Sieger als Ergebnisquelle")
        out += rows
    return out
