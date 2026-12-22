"""Zeitlich gerichtete Zuordnung von Markt-Namen. Keine Spielstände, Sieger oder späteren Matches."""
import csv
import re
from collections import Counter, defaultdict
from datetime import date, timedelta
from functools import lru_cache
from itertools import groupby
from pathlib import Path

from ..names import _ascii, MAX_ABBREVIATION


@lru_cache(maxsize=1)
def manual_aliases():
    table = {}
    with Path(__file__).with_name('aliases.csv').open(encoding='utf-8', newline='') as f:
        for r in csv.DictReader(f):
            key = r['tour'], r['alias']
            if key in table or key[0] not in ('atp', 'wta') or not all((key[1], r['canonical'], r['note'])):
                raise ValueError(f'Ungültiger Alias in aliases.csv: {key}')
            table[key] = r['canonical']
    return table


_ABBREVIATION = re.compile(r"(^|\s)(?!Jr\.|Sr\.)[A-Z][a-z]{0,%d}\." % (MAX_ABBREVIATION - 1))


def is_full(name):
    return not _ABBREVIATION.search(str(name))


@lru_cache(maxsize=None)
def tokens(name):
    return tuple(re.sub(r"[^a-z ]", " ", _ascii(name)).split())


def rotations(parts):
    return ["".join(parts[i:] + parts[:i]) for i in range(len(parts))]


@lru_cache(maxsize=None)
def keys(name):
    """Alle Namensteile, einschließlich Wiederholungen. Keine Initialen oder unscharfe Ähnlichkeit."""
    parts = tokens(name)
    if len(parts) < 2 or not is_full(name):
        return ()
    return (*rotations(parts), tuple(sorted(parts)))


@lru_cache(maxsize=None)
def _end(day):
    return (date.fromisoformat(day) + timedelta(days=16)).strftime('%Y%m%d')


def known_day(row):
    """Bei unbekanntem Spieltag erst nach dem Turnierfenster wie in build._window verwenden."""
    day = row.get('match_date')
    if not day or (row['source'] in ('sackmann', 'tml') and day == row['tourney_date']):
        return _end(row['tourney_date'])
    return day


class TourIndex:
    """Erster bekannter Einsatz je vollem Namen und Tour. Nur mit beiden Touren verwenden."""

    def __init__(self):
        self.first = defaultdict(dict)

    def add(self, tour, day, a, b):
        for name in (a, b):
            for key in keys(name):
                first = self.first[key]
                if tour not in first or day < first[tour]:
                    first[tour] = day

    def resolve(self, a, b, day):
        def tours(name):
            return {t for k in keys(name) for t, first in self.first.get(k, {}).items() if first < day}
        left, right = tours(a), tours(b)
        if len(left) == 1 and left == right and not set(keys(a)).intersection(keys(b)):
            return next(iter(left))
        return None


def resolve_markets(reference, markets, registry):
    """Pro Tour und Tag. Gleich geschriebene Namen bleiben erhalten. Nur neue Namen auf alte umleiten.

    Die alte Initial-Regel läuft nur zum Vergleich mit. Pro abweichender Entscheidung die Anzahl der
    betroffenen Namensvorkommen für update_state.json ausgeben. Keine rückwirkenden Alias-Gruppen bilden.
    """
    if not markets:
        return []
    history, calendar = defaultdict(list), defaultdict(list)
    earliest = min(r['match_date'] for r in markets)
    for r in reference:
        day = known_day(r)
        history[day].append(r)
        if day >= earliest and day == r.get('match_date'):
            calendar[day].append(r)
    days = iter(sorted(history))
    prior = next(days, None)
    last, archive, report = {}, set(), Counter()
    index, middle, confirmed = defaultdict(set), defaultdict(set), defaultdict(set)
    conflicts = set()

    def remember(name, day):
        if name not in last:
            for k in keys(name):
                index[k].add(name)
            parts = tokens(name)
            if keys(name) and len(parts) >= 3 and min(len(parts[0]), len(parts[-1])) >= 3:
                middle[parts[0], parts[-1]].add(name)
        last[name] = day

    for day, batch in groupby(sorted(markets, key=lambda r: r['match_date']), key=lambda r: r['match_date']):
        while prior and prior < day:
            for r in history.pop(prior):
                for name in (r['winner_name'], r['loser_name']):
                    if r['source'] == 'sackmann':
                        archive.add(name)
                    remember(name, prior)
            prior = next(days, None)
        rows = list(batch)
        events, fixtures, opponents = defaultdict(set), defaultdict(list), defaultdict(set)
        providers = defaultdict(set)
        for r in rows + calendar.get(day, []):
            a, b = r['winner_name'], r['loser_name']
            for name, opponent in ((a, b), (b, a)):
                events[name].add(r['tourney_name'])
                fixtures[opponent].append((name, r['source']))
                opponents[name].add(opponent)
                providers[name].add(r['source'])
        start = str(int(day[:4]) - 1) + day[4:]
        # Nur ein unabhängiger Spielplan mit identischem Gegner und passendem Namen kann
        # eine abweichende Schreibweise bestätigen. Kein Sieger, kein Spielstand.
        for group in fixtures.values():
            if len(group) < 2:
                continue
            for name, source in group:
                if name in archive or not keys(name):
                    continue
                for other, venue in group:
                    if (venue != source and other in archive and last[other] >= start and keys(other)
                            and tokens(name)[0][:2] == tokens(other)[0][:2]
                            and tokens(name)[-1] == tokens(other)[-1] and len(tokens(name)[-1]) >= 4
                            and len(events[name] | events[other]) == 1):
                        confirmed[name].add(other)
        mapped = {}
        for name in {n for r in rows for n in (r['winner_name'], r['loser_name'])}:
            mapped[name] = name
            if name in archive or not keys(name):
                continue
            active = {n for k in keys(name) for n in index.get(k, ()) if last[n] >= start}
            # Ein im Archiv geführter voller Name hat Vorrang vor Varianten anderer Quellen.
            # Hat das Archiv keinen solchen Namen, kommt ein ausgelassener Zweitname infrage.
            anchors = active & archive
            if not anchors:
                anchors = {n for n in middle.get(tokens(name), ()) if n in archive and last[n] >= start}
                anchors.update(n for n in confirmed.get(name, ()) if last[n] >= start)
            candidates = anchors or active
            if len(candidates) == 1:
                candidate = next(iter(candidates))
                # Zwei Venues können dasselbe Turnier unterschiedlich benennen. Ein Konflikt
                # setzt voraus, dass auch der Kandidat an diesem Tag separat gemeldet ist.
                different_events = candidate in events and len(events[name] | events[candidate]) > 1
                # Nur innerhalb einer Quelle sind verschiedene Turnierbezeichnungen vergleichbar.
                # Ein unklarer Abgleich zwischen Anbietern sperrt lediglich den aktuellen Tag.
                conflict = (different_events and not providers[name].isdisjoint(providers[candidate])
                            and opponents[name].isdisjoint(opponents[candidate]))
                if candidate in opponents[name] or conflict:
                    conflicts.add((name, candidate))
                if not different_events and (name, candidate) not in conflicts:
                    mapped[name] = candidate
        for r in rows:
            a, b = r['winner_name'], r['loser_name']
            for side, name in (('winner_name', a), ('loser_name', b)):
                target = mapped[name] if mapped[a] != mapped[b] else name
                old = registry.canonical(name)
                if old != name or target != name:
                    report[name, old, target] += 1
                r[side] = target
                remember(target, day)
    return [[*pair, n] for pair, n in sorted(report.items())]
