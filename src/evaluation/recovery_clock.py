"""UTC-Zeitquellen der Dev-Diagnose #137. Verifizierte Zeiten und Näherung strikt getrennt."""
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from functools import lru_cache
import hashlib
import json
import math

from ..names import _ascii
from ..sources.match_times import quarters, utc


@dataclass(frozen=True)
class Clock:
    start: datetime
    end: datetime | None = None
    suspended: bool | None = None


def elapsed(previous, current, minutes, *, verified):
    """Stunden zwischen zwei Partien. Vom aktuellen Spiel ist ausschließlich der Beginn bekannt."""
    if not previous or not current:
        return math.nan
    if verified:
        end = previous.end
        if not end or end <= previous.start:
            return math.nan
    else:
        if previous.suspended is not False or not math.isfinite(minutes) or minutes <= 0:
            return math.nan
        end = previous.start + timedelta(minutes=minutes)
    hours = (current.start - end).total_seconds() / 3600
    return hours if hours >= 0 else math.nan


@lru_cache(maxsize=30000)
def _name(value):
    return ''.join(c for c in _ascii(value) if c.isalpha())


def _pair(a, b):
    x, y = sorted((_name(a), _name(b)))
    if x and x != y:
        return x, y
    return None


def _fits_day(start, day):
    # Der lokale Spieltag kann von UTC+14 bis UTC-12 reichen.
    midnight = datetime(day.year, day.month, day.day, tzinfo=timezone.utc)
    return midnight - timedelta(hours=14) <= start < midnight + timedelta(hours=36)


def link_archive(matches, entries):
    """Pro Tour: jede ESPN-ID und jede lokale Partie höchstens einmal. Keine Ergebnisfelder."""
    if not matches.date.is_monotonic_increasing:
        raise ValueError('Matches chronologisch anordnen')
    by_id, conflicts = {}, set()
    for entry in entries:
        mid = entry['id']
        old = by_id.setdefault(mid, entry)
        if any(old[key] != entry[key] for key in ('players', 'start', 'valid')):
            conflicts.add(mid)
        elif old['suspended'] != entry['suspended']:
            # Ein unklarer Abbruch sperrt nur die spätere Verwendung als Vorgänger.
            by_id[mid] = dict(old, suspended=None)
    index = defaultdict(list)
    for mid, entry in by_id.items():
        start = utc(entry['start'])
        if mid in conflicts or not start or entry['valid'] is not True:
            continue
        if start < datetime(2018, 7, 1, tzinfo=timezone.utc) and start.strftime('%H:%M') in ('04:00', '05:00'):
            continue
        pair = _pair(*entry['players'])
        if pair:
            index[pair].append((mid, Clock(start, suspended=entry['suspended'])))
    candidates, first_day, uses = {}, {}, Counter()
    cols = ['player_a', 'player_b', 'date']
    for pos, (a, b, day) in enumerate(matches[cols].itertuples(index=False, name=None)):
        hits = [(mid, c) for mid, c in index.get(_pair(a, b), ()) if _fits_day(c.start, day)]
        # Bei überlappenden Ortszeiten darf ein späterer Spieltag keine frühere
        # Zuordnung ändern. Mehrfachbelegungen am selben Tag sperren alle Treffer.
        for mid, _ in hits:
            if first_day.setdefault(mid, day) == day:
                uses[mid] += 1
        if len(hits) == 1:
            mid, clock = hits[0]
            if first_day[mid] == day:
                candidates[pos] = mid, clock
    return {pos: c for pos, (mid, c) in candidates.items() if uses[mid] == 1}


def espn_times(matches, tour):
    digest = hashlib.sha256()
    rows = []
    for _, path in quarters(tour):
        raw = path.read_bytes()
        digest.update(raw)
        rows.extend(json.loads(raw))
    result = link_archive(matches, rows)
    print(f'ESPN {tour} sha256={digest.hexdigest()[:12]}, {len({r["id"] for r in rows})} IDs, '
          f'{len({r["id"] for r in rows if r["has_end"]})} mit Endzeit, {len(result)} zugeordnet')
    return result


def verified_times(matches, tour, path):
    """Externe, vom Lieferanten verifizierte Zeiten. Kein Auffüllen aus ESPN oder Minuten."""
    print(f'UTC {tour} sha256={hashlib.sha256(path.read_bytes()).hexdigest()[:12]}')
    by_id = {}
    with path.open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        if not {'tour', 'match_id', 'start_utc', 'end_utc'}.issubset(reader.fieldnames or ()):
            raise ValueError('Erwartet tour,match_id,start_utc,end_utc')
        for r in reader:
            if r['tour'] != tour:
                continue
            mid = r['match_id']
            start, end = utc(r['start_utc']), utc(r['end_utc'])
            if not mid or mid in by_id or not start or (r['end_utc'] and (not end or end <= start)):
                raise ValueError(f'Fehlerhafte UTC-Angabe oder doppelte ID in Zeile {reader.line_num}')
            by_id[mid] = Clock(start, end)
    unique = ~matches.match_id.duplicated(keep=False)
    return {pos: by_id[mid] for pos, (mid, date, ok) in enumerate(zip(matches.match_id, matches.date, unique))
            if ok and mid in by_id and _fits_day(by_id[mid].start, date)}
