"""Einmaliges ESPN-Zeitarchiv für #137. Kein Update der Matchdaten und keine Ergebnisfelder.

    python -m src.sources.match_times

Pro Tour und Quartal genau eine Datei. Bereits vorhandene Dateien bleiben unverändert.
"""
from datetime import datetime, timezone
import json
from pathlib import Path
import time

from .common import RAW_DIR, http_get
from .espn import SCOREBOARD_URL, SINGLES

ROOT = Path(RAW_DIR) / 'match_times'
FIRST, LAST = 2015, 2024


def utc(value):
    """Bewusst keine Annahme über lokal angegebene Uhrzeiten."""
    if not value:
        return None
    try:
        dt = datetime.fromisoformat(str(value).replace('Z', '+00:00'))
    except ValueError:
        return None
    return dt.astimezone(timezone.utc) if dt.tzinfo else None


def extract(scoreboard, tour):
    for event in scoreboard['events']:
        for group in event.get('groupings', []):
            if group.get('grouping', {}).get('displayName') != SINGLES[tour]:
                continue
            for match in group.get('competitions', []):
                start = utc(match.get('startDate'))
                if not start or not FIRST <= start.year <= LAST or not match.get('id'):
                    continue
                names = [(p.get('athlete') or {}).get('displayName') for p in match.get('competitors', [])]
                if len(names) != 2 or not all(names):
                    continue
                # Keine Gewinnerreihenfolge. Unterbrechungen gelten nur für das VORHERIGE Match.
                yield dict(id=str(match['id']), players=sorted(names), start=start.isoformat(),
                           valid=match.get('timeValid') is True, suspended=match.get('wasSuspended'),
                           has_end=bool(utc(match.get('endDate'))))


def quarters(tour, root=ROOT):
    for year in range(FIRST, LAST + 1):
        for i, span in enumerate(('0101-0331', '0401-0630', '0701-0930', '1001-1231'), 1):
            a, b = span.split('-')
            yield f'{year}{a}-{year}{b}', root / f'{tour}-{year}q{i}.json'


def download(tour, root=ROOT):
    root.mkdir(exist_ok=True, parents=True)
    for period, path in quarters(tour, root):
        if path.exists():
            continue
        url = SCOREBOARD_URL.format(tour=tour, day=period) + '&limit=100'
        response = http_get(url)
        if response is None:
            raise RuntimeError(f'Kein Zeitarchiv für {tour} {period}')
        payload = response.json()
        rows = list(extract(payload, tour))
        # Die Tourpause im Frühjahr 2020 kann ein leeres Quartal ergeben.
        if (not rows and period != '20200401-20200630') or len(payload['events']) >= 100:
            raise ValueError(f'Leeres oder gekürztes Quartal {period} auf {tour}')
        with path.open('x', encoding='utf-8') as f:
            json.dump(rows, f, ensure_ascii=False)
        print(path.name, len(rows), flush=True)
        time.sleep(0.5)


if __name__ == '__main__':
    for selected in SINGLES:
        download(selected)
