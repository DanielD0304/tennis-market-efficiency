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
    """
    (Tour, Schreibweise) -> (Zielname, erstes Jahr) aus aliases.csv. Der Alias gilt für Turniere ab diesem Jahr, '' heißt
    in allen Jahren. Ein Alias ohne `since` kann das Dev-Fenster ändern und braucht vorher eine Messung (#41).
    """
    table = {}
    with Path(__file__).with_name('aliases.csv').open(encoding='utf-8', newline='') as f:
        for r in csv.DictReader(f):
            key = r['tour'], r['alias']
            if (key in table or key[0] not in ('atp', 'wta') or not all((key[1], r['canonical'], r['note']))
                    or not re.fullmatch(r'(20\d\d)?', r['since'])):
                raise ValueError(f'Ungültiger Alias in aliases.csv: {key}')
            table[key] = r['canonical'], r['since']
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


def same_spelling(a, b):
    """Verschieden sind nur Groß-/Kleinschreibung, Akzente, Bindestriche oder Leerzeichen."""
    joined = "".join(tokens(a))
    return bool(joined) and joined == "".join(tokens(b))


@lru_cache(maxsize=None)
def is_variant(a, b):
    """
    Kann derselbe Spieler gemeint sein? Gleiche Namensteile, ein fehlender Namensteil oder gleicher Nachname mit
    gleichem Anfang des Vornamens. Allein kein Beleg, nur zusammen mit demselben Match bei zwei Quellen.
    """
    x, y = tokens(a), tokens(b)
    if len(x) < 2 or len(y) < 2 or not is_full(a) or not is_full(b):
        return False
    return (not set(keys(a)).isdisjoint(keys(b)) or set(x) <= set(y) or set(y) <= set(x)
            or (x[0][:2] == y[0][:2] and x[-1] == y[-1] and len(x[-1]) >= 4))


def shares_part(a, b):
    """Mindestens ein gemeinsamer Namensteil ('Petr Nesterov', 'Pyotr Nesterov'). Schwach: gilt auch für Geschwister."""
    return is_full(a) and is_full(b) and any(len(w) > 1 for w in set(tokens(a)) & set(tokens(b)))


_ITF = re.compile(r"\b(?:ITF|[MW]\d{2,3})\b")


@lru_cache(maxsize=None)
def different_places(a, b):
    """
    Zwei ITF-Bezeichnungen mit verschiedenen Orten ('M15 Delta', 'ITF Alpha'). ITF-Turniere heißen immer nach dem Ort.
    Haupttour und Challenger tragen oft Sponsorennamen ('ATP Umag', 'Croatia Open'), dort sagt der Name nichts.
    """
    if not _ITF.search(a) or not _ITF.search(b):
        return False
    x, y = ({w for w in tokens(n) if len(w) > 2 and w not in ('itf', 'men', 'women', 'singles')} for n in (a, b))
    return bool(x and y) and x.isdisjoint(y)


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


def resolve_markets(reference, markets, registry, people=()):
    """Pro Tour und Tag. Gleich geschriebene Namen bleiben erhalten. Nur neue Namen auf alte umleiten.

    people: (Name, Geburtsdatum) aus der Spielerliste. Stehen dort beide Schreibweisen mit verschiedenem Geburtsdatum, sind
    es zwei Personen ('Pedro Rodrigues' und 'Pedro Rodrigues Longobardi'), auch wenn eine Quelle beide gleich nennt.

    Die alte Initial-Regel läuft nur zum Vergleich mit. Pro abweichender Entscheidung die Anzahl der
    betroffenen Namensvorkommen für update_state.json ausgeben. Keine rückwirkenden Alias-Gruppen bilden.

    Stärkster Beleg ist dasselbe Match bei zwei Quellen: gleicher Tag, gleicher Gegner, ähnlicher Name. Wie die
    Quellen das Turnier nennen ('M15 Getxo', 'ITF Getxo'), spielt dann keine Rolle. Geprüft am Sieger, den die Regel
    nicht kennt: In 3.230 solchen Paaren nennen Kalshi und Polymarket immer denselben (docs/EXPERIMENTS.md, #41).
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
    first, last, archive, report = {}, {}, set(), Counter()
    index, middle, confirmed = defaultdict(set), defaultdict(set), defaultdict(set)
    conflicts, met = set(), defaultdict(set)
    born = defaultdict(set)
    for name, dob in people:
        if dob:
            born["".join(tokens(name))].add(dob)

    def remember(name, day):
        if name not in last:
            for k in keys(name):
                index[k].add(name)
            parts = tokens(name)
            if keys(name) and len(parts) >= 3 and min(len(parts[0]), len(parts[-1])) >= 3:
                middle[parts[0], parts[-1]].add(name)
            first[name] = day
        last[name] = day

    def seniority(name, day):
        """Unter zwei neuen Schreibweisen bleibt die zuerst bekannte, sonst die mit mehr Namensteilen."""
        return first.get(name, day), -len(tokens(name)), name

    for day, batch in groupby(sorted(markets, key=lambda r: r['match_date']), key=lambda r: r['match_date']):
        while prior and prior < day:
            for r in history.pop(prior):
                for name in (r['winner_name'], r['loser_name']):
                    if r['source'] == 'sackmann':
                        archive.add(name)
                    remember(name, prior)
            prior = next(days, None)
        rows = list(batch)
        events, providers, plan = defaultdict(set), defaultdict(set), defaultdict(set)
        opponents, fixtures = defaultdict(set), defaultdict(lambda: defaultdict(set))
        for r in rows + calendar.get(day, []):
            a, b = r['winner_name'], r['loser_name']
            for name, opponent in ((a, b), (b, a)):
                events[name].add(r['tourney_name'])
                providers[name].add(r['source'])
                opponents[name].add(opponent)
                plan[name].add((r['source'], opponent, r['tourney_name']))
                fixtures[tuple(sorted(tokens(opponent)))][r['source']].add(name)
        start = str(int(day[:4]) - 1) + day[4:]

        def same_opponent(a, b):
            return tokens(a) == tokens(b) or is_variant(a, b) or b in confirmed[a] or a in confirmed[b]

        def same_match(name, other):
            """Melden zwei Quellen beide Schreibweisen gegen denselben Gegner? Kein Sieger, kein Spielstand."""
            return any(source != venue and not different_places(event, label) and same_opponent(a, b)
                       for source, a, event in plan[name] for venue, b, label in plan[other])

        def clash(name, other):
            """
            Führt eine Quelle beide heute an verschiedenen Turnieren und gegen verschiedene Gegner? Nur innerhalb einer
            Quelle sind die Bezeichnungen der Turniere vergleichbar.
            """
            for source in providers[name] & providers[other]:
                x, y = ([(a, event) for s, a, event in plan[n] if s == source] for n in (name, other))
                if {e for _, e in x}.isdisjoint(e for _, e in y) and not any(
                        same_opponent(a, b) for a, _ in x for b, _ in y):
                    return True
            return False

        # Ein ähnlicher Name genügt nur, wenn jede der beiden Quellen genau einen Spieler gegen diesen Gegner führt.
        # Ist nur ein Namensteil gleich, muss das an zwei Tagen so sein: Bei einem einzigen gemeinsamen Match waren
        # falsche Paare dabei. Zwei Namen aus dem Archiv bleiben immer getrennt (Geschwister).
        found = []
        for sources in fixtures.values():
            single = [next(iter(names)) for names in sources.values() if len(names) == 1]
            for name in single:
                if name in archive or not keys(name):
                    continue
                for other in single:
                    if other == name or not shares_part(name, other) or not same_match(name, other):
                        continue
                    met[name, other].add(day)
                    if ((is_variant(name, other) or len(met[name, other]) > 1)
                            and (last.get(other, '') >= start if other in archive
                                 else seniority(other, day) < seniority(name, day))):
                        found.append((name, other))
        for name, other in found:  # erst am Ende, sonst hinge das Ergebnis an der Reihenfolge der Zeilen
            confirmed[name].add(other)

        def known_as(name):
            """Der eine Spieler, für den diese Schreibweise steht, oder None (unbekannt oder mehrdeutig)."""
            similar = {n for k in keys(name) for n in index.get(k, ())}
            active = {n for n in similar if last[n] >= start}
            # Ein im Archiv geführter voller Name hat Vorrang vor Varianten anderer Quellen.
            # Hat das Archiv keinen solchen Namen, kommt ein ausgelassener Zweitname infrage.
            anchors = active & archive
            if not anchors:
                anchors = {n for n in middle.get(tokens(name), ()) if n in archive and last[n] >= start}
                anchors.update(n for n in confirmed.get(name, ()) if n in archive and last[n] >= start)
            if not anchors:
                # Verschiedene Schreibung desselben Namens zählt wie ein gleich geschriebener: ohne Aktivitätsgrenze
                anchors = {n for n in similar & archive if same_spelling(n, name)}
            candidates = anchors or {n for n in confirmed.get(name, ()) if n not in archive} or active
            return next(iter(candidates)) if len(candidates) == 1 else None

        def two_people(name, other):
            x, y = (born.get("".join(tokens(n)), ()) for n in (name, other))
            return bool(x and y) and x.isdisjoint(y)

        mapped = {}
        for name in {n for r in rows for n in (r['winner_name'], r['loser_name'])}:
            mapped[name] = name
            if name in archive or not keys(name):
                continue
            candidate = known_as(name)
            if candidate and candidate not in archive:  # selbst nur eine Schreibweise eines Archivnamens?
                candidate = known_as(candidate) or candidate
            if candidate and not two_people(name, candidate):
                # Ein Konflikt setzt voraus, dass auch der Kandidat an diesem Tag in einem anderen Match gemeldet ist.
                # Ein unklarer Abgleich zwischen Anbietern sperrt lediglich den aktuellen Tag. Unterscheidet sich nur die
                # Schreibung, sperrt er nicht: Gleich geschriebene Namen werden dort auch nicht geprüft.
                different_events = (candidate in events and len(events[name] | events[candidate]) > 1
                                    and not same_spelling(name, candidate) and not same_match(name, candidate))
                if candidate in opponents[name] or clash(name, candidate):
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
