"""
Audit der Spieler-Identitäten (#41, Punkt 1): rein diagnostisch, führt nichts zusammen.

Für jede Entität (Tour, Name), die erst ab dem Stichtag auftaucht, sucht der Audit unter den Spielern derselben Tour
mit Einsätzen vor dem Stichtag plausible Kandidaten:
    same_player  build._same_player (Kurzformen, Reihenfolge, Teilname, ähnlicher Vorname)
    tokens       dieselben Namensteile in anderer Reihenfolge
    edit:N       kleine Editierdistanz N der sortierten Namensteile (1 bei bis zu 8 Buchstaben, sonst 2)
Ohne Kandidat steht die Entität allein in einer Zeile.

Belege je Paar, bezogen auf das erste Auftauchen der neuen Entität: letzter Einsatz des Kandidaten davor, Lücke in
Tagen, Matches in den 12 Monaten davor, Level, Quellen und Geburtsdatum. Was danach kommt, ist nur retrospektiv zur
Prüfung: Matches des Kandidaten ab dem Auftauchen, Tage mit beiden im selben Turnier, Spiele gegeneinander und Tage,
an denen beide in verschiedenen Turnieren spielten. Ein solcher Konflikt ist sicher, wenn beide Zeilen ein echtes
Matchdatum tragen; steht nur der Turnierstart da (Sackmann, TennisMyLife bei Challenger), ist er unsicher.

    python -m src.sources.identity_audit --matches data/matches.csv --cutoff 20260601 --output data/identity_audit.csv

Die Ausgabe wird nur neu angelegt, eine vorhandene Datei bleibt unangetastet.
"""
import argparse
import csv
import os
import re
import sys
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from datetime import date

from .build import _level_words, _same_player, _surnames
from .market_names import rotations as _rotations, tokens as _tokens
from .markets import DOUBLES, JUNIOR, SHOW, TEAM

FIELDS = ('tour', 'level', 'tourney_id', 'tourney_name', 'tourney_date', 'match_date',
          'winner_name', 'loser_name', 'winner_dob', 'loser_dob', 'source')
START_ONLY_SOURCES = ('sackmann', 'tml')  # match_date gleich Turnierstart heißt dort: Tag unbekannt

COLUMNS = ['tour', 'neu', 'neu_erst', 'neu_letzt', 'neu_n', 'neu_level', 'neu_quellen', 'neu_dob', 'hinweis',
           'kandidaten', 'rang', 'kandidat', 'belege', 'kand_erst', 'kand_letzt_vorher', 'luecke_tage', 'kand_12m',
           'kand_level', 'kand_quellen', 'kand_dob', 'dob', 'nachher_n', 'gleiches_turnier_tage',
           'konflikt_sicher', 'konflikt_unsicher', 'gegeneinander']

_DAYS = {}


def _day(value):
    """'20260601' (auch mit Uhrzeit oder '.0') -> Ordinalzahl, sonst None."""
    s = str(value or '')[:8]
    if s not in _DAYS:
        try:
            _DAYS[s] = date(int(s[:4]), int(s[4:6]), int(s[6:8])).toordinal()
        except ValueError:
            _DAYS[s] = None
    return _DAYS[s]


def _ymd(ordinal):
    return date.fromordinal(ordinal).strftime('%Y%m%d') if ordinal else ''


def _dob(value):
    digits = re.sub(r"\D", "", str(value or '').split('.')[0])
    return digits[:8] if len(digits) >= 8 else ''


def _counts(counter):
    return ' '.join(f'{k}:{n}' for k, n in counter.most_common() if k)


class Entity:
    __slots__ = ('tour', 'name', 'apps', 'days', 'levels', 'sources', 'dobs')

    def __init__(self, tour, name):
        self.tour, self.name = tour, name
        self.apps = []  # (Tag, echtes Datum?, Turnier, Gegner)
        self.levels, self.sources, self.dobs = Counter(), set(), Counter()

    def finish(self):
        self.apps.sort(key=lambda a: a[0])
        self.days = [a[0] for a in self.apps]

    @property
    def first(self):
        return self.days[0]

    @property
    def dob(self):
        return self.dobs.most_common(1)[0][0] if self.dobs else ''


def collect(rows):
    """Zeilen (Dicts mit FIELDS) -> {(Tour, Name): Entity}."""
    entities, events = {}, {}
    for r in rows:
        start = _day(r.get('tourney_date'))
        md = str(r.get('match_date') or '')[:8]
        day = _day(md) if md else start
        if day is None:
            continue
        exact = bool(md) and (md != str(r.get('tourney_date') or '')[:8] or r.get('source') not in START_ONLY_SOURCES)
        tname = r.get('tourney_name') or ''
        key = (r.get('tourney_id') or '', tname, start)
        event = events.get(key)
        if event is None:
            event = events[key] = (key[0], _level_words(tname, ''), tname)
        tour = r.get('tour') or 'atp'
        for side, other in (('winner', 'loser'), ('loser', 'winner')):
            name = r.get(f'{side}_name')
            if not name:
                continue
            ent = entities.get((tour, name))
            if ent is None:
                ent = entities[(tour, name)] = Entity(tour, name)
            ent.apps.append((day, exact, event, r.get(f'{other}_name')))
            ent.levels[r.get('level') or ''] += 1
            if r.get('source'):
                ent.sources.add(r['source'])
            dob = _dob(r.get(f'{side}_dob'))
            if dob:
                ent.dobs[dob] += 1
    for ent in entities.values():
        ent.finish()
    return entities


def _same_event(a, b):
    """Dasselbe Turnier am selben Tag: gleiche ID oder ein gemeinsames Namenswort (Quellen benennen verschieden)."""
    return a is b or (a[0] and a[0] == b[0]) or bool(a[1] & b[1])


def _distance(a, b, limit):
    """Levenshtein-Distanz, None wenn sie limit übersteigt."""
    if abs(len(a) - len(b)) > limit:
        return None
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        if min(cur) > limit:
            return None
        prev = cur
    return prev[-1] if prev[-1] <= limit else None


def _deletions(token):
    """Der Namensteil und alle Varianten mit einem Buchstaben weniger, nur ab 4 Buchstaben (sonst zu viele Treffer)."""
    if len(token) < 4:
        return {token}
    return {token} | {token[:i] + token[i + 1:] for i in range(len(token))}


def _keys(name):
    """Nachnamen-Varianten für die Vorsortierung; ein Initial am Ende ('Medvedev D.' -> 'd') wäre zu unscharf."""
    return [k for k in _surnames(name) if len(k) >= 2]


def _joined(name):
    return ''.join(sorted(_tokens(name)))


class CandidateIndex:
    """Vorsortierung der alten Namen einer Tour, damit nicht jeder neue Name gegen alle geprüft wird."""

    def __init__(self, names):
        self.by_sorted, self.by_surname, self.by_rotation = defaultdict(set), defaultdict(set), defaultdict(set)
        self.by_token, self.near = defaultdict(set), defaultdict(set)
        for n in names:
            toks = _tokens(n)
            self.by_sorted[tuple(sorted(toks))].add(n)
            for k in _keys(n):
                self.by_surname[k].add(n)
            for r in _rotations(toks):
                self.by_rotation[r].add(n)
            for t in set(toks):
                if len(t) >= 2:
                    self.by_token[t].add(n)
        for t in self.by_token:
            for v in _deletions(t):
                self.near[v].add(t)

    def find(self, name):
        """-> {alter Name: [Belege]}"""
        toks = _tokens(name)
        found = defaultdict(list)
        if not toks:
            return found
        for o in self.by_sorted.get(tuple(sorted(toks)), ()):
            found[o].append('tokens')

        pool = set()
        for k in _keys(name):
            pool |= self.by_surname.get(k, set())
        for r in _rotations(toks):
            pool |= self.by_rotation.get(r, set())
        mine = set(toks)
        # Teilname mit gleichem Vornamen ('Pedro Martinez' in 'Pedro Martinez Portero'): nur Teilmengen prüfen
        pool |= {o for o in self.by_token.get(toks[0], ()) if mine <= set(_tokens(o)) or set(_tokens(o)) <= mine}
        for o in pool:
            if _same_player(name, o):
                found[o].append('same_player')

        # Editierdistanz: höchstens ein Namensteil darf weiter als eine Löschung abweichen
        sig = [t for t in toks if len(t) >= 2]
        hits = Counter()
        for t in sig:
            near = {n for v in _deletions(t) for n in self.near.get(v, ())}
            hits.update(set().union(*(self.by_token[n] for n in near)) if near else ())
        joined = ''.join(sorted(toks))
        limit = 1 if len(joined) <= 8 else 2
        need = max(1, len(sig) - 1)
        for o, c in hits.items():
            if c >= need:
                d = _distance(joined, _joined(o), limit)
                if d is not None:
                    found[o].append(f'edit:{d}')
        return found


def evidence(new, old):
    """Belege für das Paar, bezogen auf das erste Auftauchen der neuen Entität."""
    first = new.first
    i = bisect_left(old.days, first)
    last_before = old.days[i - 1] if i else None
    later = defaultdict(list)
    for day, exact, event, _ in old.apps[i:]:
        later[day].append((exact, event))
    same, sure, unsure = set(), set(), set()
    for day, exact, event, _ in new.apps:
        for other_exact, other_event in later.get(day, ()):
            if _same_event(event, other_event):
                same.add(day)
            elif exact and other_exact:
                sure.add(day)
            else:
                unsure.add(day)
    dob = '' if not (new.dob and old.dob) else ('gleich' if new.dob == old.dob else 'abweichend')
    return {
        'kand_erst': _ymd(old.first),
        'kand_letzt_vorher': _ymd(last_before),
        'luecke_tage': first - last_before if last_before else '',
        'kand_12m': i - bisect_left(old.days, _day(str(date.fromordinal(first).year - 1) + _ymd(first)[4:])
                                   or first - 365),  # 29. Februar
        'kand_level': _counts(old.levels),
        'kand_quellen': '+'.join(sorted(old.sources)),
        'kand_dob': old.dob,
        'dob': dob,
        'nachher_n': len(old.days) - i,
        'gleiches_turnier_tage': len(same),
        'konflikt_sicher': len(sure),
        'konflikt_unsicher': len(unsure),
        'gegeneinander': sum(1 for a in new.apps if a[3] == old.name),
    }


def _hint(ent):
    """Märkte, die nicht in die Profi-Daten gehören (#41, Punkt 4): Doppel, Junioren, Show."""
    names = {a[2][2] for a in ent.apps}
    hints = []
    if TEAM.search(ent.name) or any(DOUBLES.search(n) for n in names):
        hints.append('doppel')
    if any(JUNIOR.search(n) for n in names):
        hints.append('junioren')
    if any(SHOW.search(n) for n in names):
        hints.append('show')
    return ' '.join(hints)


def _rank(item):
    belege, ev = item[1], item[2]
    edit = min((int(b[5:]) for b in belege if b.startswith('edit:')), default=9)
    return ('same_player' not in belege, 'tokens' not in belege, edit, ev['kand_12m'] == 0,
            ev['luecke_tage'] if ev['luecke_tage'] != '' else 10 ** 6, item[0].name)


def audit(entities, cutoff):
    """-> Zeilen mit COLUMNS, je neue Entität ihre Kandidaten nach Rang, ohne Kandidat eine Zeile."""
    cut = _day(cutoff)
    out = []
    for tour in sorted({t for t, _ in entities}):
        mine = [e for (t, _), e in entities.items() if t == tour]
        old = {e.name: e for e in mine if e.first < cut}
        new = sorted((e for e in mine if e.first >= cut), key=lambda e: e.name)
        index = CandidateIndex(old)
        for ent in new:
            base = {'tour': tour, 'neu': ent.name, 'neu_erst': _ymd(ent.first), 'neu_letzt': _ymd(ent.days[-1]),
                    'neu_n': len(ent.days), 'neu_level': _counts(ent.levels),
                    'neu_quellen': '+'.join(sorted(ent.sources)), 'neu_dob': ent.dob, 'hinweis': _hint(ent)}
            found = [(old[o], belege, evidence(ent, old[o])) for o, belege in index.find(ent.name).items()]
            found.sort(key=_rank)
            base['kandidaten'] = len(found)
            if not found:
                out.append(base)
            for rank, (cand, belege, ev) in enumerate(found, 1):
                out.append({**base, 'rang': rank, 'kandidat': cand.name, 'belege': '+'.join(belege), **ev})
    return out


def load(path):
    """Nur die nötigen Spalten von matches.csv, zeilenweise."""
    with open(path, newline='', encoding='utf-8') as f:
        reader = csv.reader(f)
        header = next(reader)
        cols = [(c, header.index(c)) for c in FIELDS if c in header]
        for row in reader:
            yield {c: row[i] for c, i in cols if i < len(row)}


def write(rows, path):
    """Legt die Datei neu an; ist sie schon da, bricht das mit FileExistsError ab."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, 'x', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)


def summary(rows):
    lines = []
    for tour in sorted({r['tour'] for r in rows}):
        new = {r['neu']: r for r in rows if r['tour'] == tour}
        with_cand = sum(1 for r in new.values() if r['kandidaten'])
        hinted = Counter(h for r in new.values() for h in r['hinweis'].split())
        lines.append(f"{tour}: {len(new)} neue Entitäten, {with_cand} mit Kandidat, {len(new) - with_cand} ohne"
                     + (f", Hinweise {_counts(hinted)}" if hinted else ''))
    return '\n'.join(lines)


def compare_years(entities, year):
    """Festes Fenster aus #41. Für jedes Jahr gleich viel Nachbeobachtung bis 15. November."""
    for tour in sorted({t for t, _ in entities}):
        players = [e for (t, _), e in entities.items() if t == tour]
        for y in range(year - 2, year + 1):
            start, mid, stop = (_day(f'{y}{md}') for md in ('0601', '0620', '1115'))
            new = frequent = ended = 0
            for e in players:
                n = bisect_right(e.days, stop)
                if start <= e.first <= stop:
                    new += 1
                    frequent += n >= 5
                if n >= 50 and start <= e.days[n - 1] <= mid:
                    ended += 1
            yield f'{tour} {y}: neu {new}, davon ≥5 Spiele {frequent}, Ende 01.–20.06. (≥50 Spiele) {ended}'


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    p.add_argument('--matches', default=os.path.join('data', 'matches.csv'))
    p.add_argument('--cutoff', default='20260601', help='YYYYMMDD, Entitäten ab diesem Tag (inklusive) gelten als neu')
    p.add_argument('--output', default=os.path.join('data', 'identity_audit.csv'))
    args = p.parse_args(argv)
    if len(args.cutoff) != 8 or _day(args.cutoff) is None:
        p.error('--cutoff braucht das Format YYYYMMDD')
    if os.path.exists(args.output):
        sys.exit(f'{args.output} existiert schon, bitte anderen Pfad wählen (nichts überschrieben)')
    entities = collect(load(args.matches))
    rows = audit(entities, args.cutoff)
    write(rows, args.output)
    print(summary(rows))
    if args.cutoff.endswith('0601'):
        for line in compare_years(entities, int(args.cutoff[:4])):
            print(line)
    print(f'{len(rows)} Zeilen -> {args.output}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
