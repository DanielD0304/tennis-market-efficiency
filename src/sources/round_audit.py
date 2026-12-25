"""
ITF-Matches nach Hauptfeld und Qualifikation, vor und nach dem Quellenwechsel im Juni 2026 (#160). Rein diagnostisch:
ändert keine Daten, und keine hier abgeleitete Runde geht in den Build oder ins Training.

Das Sackmann-Archiv nennt die Runde, die Märkte nicht. Kalshi nennt sie im Regeltext (odds/rounds.py), aber auch
Qualifikationsspiele heißen dort 'Round of 32' oder 'Round of 16'. Den Unterschied macht der Turnierbaum:
    Bezeichnung   Viertelfinale, Halbfinale und Finale gibt es nur im Hauptfeld, 'Round of 64' bei 32 Plätzen nur in der
                  Qualifikation. Einzelne WTA-Turniere haben 48 Plätze (W50 Heraklion): Dort führen mehr als acht
                  'Round of 64' direkt in die Runde der 32, so viele Qualifikanten gibt es in keinem Feld.
    Baum          wer im Viertelfinale steht, hat davor das Achtelfinale gewonnen, davor die erste Runde
    Weg           der Sieger spielt danach die erste Runde des Hauptfelds oder ein weiteres Qualifikationsspiel
    Feld voll     alle 16 (R32) oder 8 (R16) Matches der Runde sind bekannt, weitere davor sind Qualifikation
Wer am selben Ort gerade ein Hauptfeld-Match gewonnen hat, spielt keine Qualifikation (Finale vor der Folgewoche).
Alles andere bleibt 'unklar'. Der Baum sieht spätere Matches, taugt also nur für die Rückschau. Grenze: Fehlt das Match der
ersten Runde ganz und hieß das letzte Qualifikationsspiel 'Round of 32', rückt dieses an seine Stelle.

    python -m src.odds.rounds
    python -m src.sources.round_audit --matches data/matches.csv --output data/round_audit.csv

Die Ausgabe wird nur neu angelegt, eine vorhandene Datei bleibt unangetastet.
"""
import argparse
import os
import random
import re
import sys
from collections import Counter, defaultdict
from difflib import SequenceMatcher

import pandas as pd

from ..odds.rounds import PATH as ROUNDS_PATH
from ..odds.schema import HISTORY_DIR
from .build import _level_words
from .market_names import shares_part, tokens
from .markets import VENUES

MAIN, QUALI, UNCLEAR, DOUBLE = 'Hauptfeld', 'Qualifikation', 'unklar', 'doppelt?'
CLASSES = [MAIN, QUALI, UNCLEAR, DOUBLE]
BEFORE = {'F': 'SF', 'SF': 'QF', 'QF': 'R16', 'R16': 'R32'}  # Runde davor im 32er-Feld der ITF
FULL = {'R32': 16, 'R16': 8}
QUALIFIERS = 8  # höchstens so viele kommen aus der Qualifikation ins Hauptfeld
ARCHIVED = 20  # so viele der 31 Hauptfeld-Matches müssen im Archiv stehen, damit eine Ausgabe zur Prüfung zählt
PAUSE = 3  # Tage: längere Lücke = nächste Ausgabe des Turniers, und so lange wartet ein Qualifikant höchstens
TEAM = r'\bCup\b'  # Billie Jean King Cup: kein ITF-Turnier, kein Hauptfeld
LATE = {'QF': 1, 'SF': 2, 'F': 3}  # gibt es nur im Hauptfeld
ARCHIVE_MAIN = {'R128', 'R64', 'R32', 'R16', 'QF', 'SF', 'F'}
COLUMNS = ['tour', 'level', 'tourney_name', 'tourney_date', 'match_date', 'round', 'winner_name', 'loser_name', 'source']


def _key(name):
    return tuple(sorted(tokens(name)))


def _event(r):
    """Tour und Turnier. Kalshi schreibt den Bundesstaat mal dazu und mal nicht ('M25 Alpha', 'M25 Alpha, FL')."""
    return r['tour'], re.sub(r',? [A-Z]{2}$', '', r['tourney'])


def _editions(rows):
    """
    Nummer der Ausgabe je Match (rows nach Beginn sortiert). Manche Orte spielen jede Woche: Nach einem Halbfinale oder
    Finale beginnt mit der nächsten frühen Runde eine neue Ausgabe. Ein Finale, das erst nach den ersten
    Qualifikationsspielen der Folgewoche beginnt, gehört trotzdem zur alten.
    """
    runs, count = defaultdict(list), 0
    for r in rows:
        own, late = runs[_event(r)], LATE.get(r['label'], 0)
        near = [x for x in own[-2:] if (r['start'] - x['last']).total_seconds() <= PAUSE * 86400]
        run = next((x for x in near if late and 0 < x['late'] <= late), None)
        if run is None and near and near[-1] is own[-1] and (late or own[-1]['late'] < LATE['SF']):
            run = own[-1]
        if run is None:
            count += 1
            run = {'nr': count, 'late': 0}
            own.append(run)
        run.update(last=r['start'], late=max(run['late'], late))
        yield run['nr']


def classify(events):
    """
    Kalshi-Matches (Dicts mit tour, tourney, start, winner, loser, label) -> dieselben Dicts, nach Beginn sortiert, mit
    'runde' (nur Hauptfeld), 'klasse', 'beleg' und 'ausgabe'.
    """
    rows = sorted(events, key=lambda r: r['start'])
    played = defaultdict(list)
    for i, (r, edition) in enumerate(zip(rows, list(_editions(rows)))):
        r.update(ausgabe=edition, runde=r['label'] if r['label'] in LATE else '', klasse='', beleg='')
        if r['runde']:
            r.update(klasse=MAIN, beleg='Bezeichnung')
        r['_place'] = {}
        for name in (_key(r['winner']), _key(r['loser'])):
            r['_place'][name] = len(played[_event(r), name])
            played[_event(r), name].append(i)

    def neighbour(r, name, step):
        """Match von name direkt vor (-1) oder nach (+1) r in derselben Ausgabe, None bei gleicher Startzeit."""
        own = played[_event(r), name]
        at = r['_place'][name] + step
        other = rows[own[at]] if 0 <= at < len(own) else None
        return other if other and other['ausgabe'] == r['ausgabe'] and other['start'] != r['start'] else None

    for after in ('QF', 'R16'):
        for r in rows:
            if r['runde'] == after:
                for name in r['_place']:
                    b = neighbour(r, name, -1)
                    if b and not b['klasse'] and _key(b['winner']) == name and b['label'] == BEFORE[after]:
                        b.update(runde=BEFORE[after], klasse=MAIN, beleg='Baum')
    first = defaultdict(list)  # Ausgabe -> 'Round of 64', deren Sieger direkt danach die Runde der 32 spielt
    for r in rows:
        if r['label'] == 'R64':
            b = neighbour(r, _key(r['winner']), 1)
            if b and b['runde'] == 'R32':
                first[r['ausgabe']].append(r)
    big = {e for e, v in first.items() if len(v) > QUALIFIERS}
    for e in big:
        for r in first[e]:
            r.update(runde='R64', klasse=MAIN, beleg='Baum')
    for r in reversed(rows):  # rückwärts: das nächste Match des Siegers ist dann schon eingeordnet
        if not r['klasse']:
            b = neighbour(r, _key(r['winner']), 1)
            if r['label'] == 'Q' or r['label'] == 'R64' and r['ausgabe'] not in big:
                r.update(klasse=QUALI, beleg='Bezeichnung')
            elif b and (b['runde'] == 'R32' or b['klasse'] == QUALI):
                r.update(klasse=QUALI, beleg='Weg')
    full, first = full_rounds(rows), _first_day(rows)
    for r in rows:
        del r['_place']
        if not r['klasse']:
            own = [r['label']] if r['label'] else FULL  # ohne Bezeichnung müssen beide Runden voll sein
            done = all((r['ausgabe'], k) in full for k in own) and _day(r) < first[r['ausgabe'], 'R16']
            r.update(zip(('klasse', 'beleg'), (QUALI, 'Feld voll') if done else (UNCLEAR, '')))
    return rows


def full_rounds(rows):
    """{(Ausgabe, Runde)} der Hauptfeld-Runden, deren Matches alle bekannt sind."""
    count = Counter((r['ausgabe'], r['runde']) for r in rows)
    return {(e, k) for (e, k), n in count.items() if n >= FULL.get(k, 99)}


def _day(event):
    return event['start'].strftime('%Y%m%d')


def _first_day(rows):
    """(Ausgabe, Runde) -> erster Spieltag dieser Hauptfeld-Runde, '' ohne solches Match."""
    out = defaultdict(str)
    for r in rows:
        if r['runde']:
            key = r['ausgabe'], r['runde']
            out[key] = min(out[key] or _day(r), _day(r))
    return out


def _week(day, place):
    """(Woche, Ort). ITF-Wochen beginnen mit der Qualifikation am Sonntag."""
    return (pd.Timestamp(day) + pd.Timedelta(days=1)).strftime('%G%V'), ' '.join(sorted(_level_words(place)))


def _pick(row, events):
    """Kalshi-Match zu einer Zeile aus matches.csv: Der Build kann beide Namen anders schreiben als der Markt."""
    def score(e):
        return sum(2 if _key(a) == _key(b) else shares_part(a, b)
                   for a, b in ((row['winner_name'], e['winner']), (row['loser_name'], e['loser'])))
    best = sorted(((score(e), i) for i, e in enumerate(events)), reverse=True)[:2]
    return events[best[0][1]] if best and best[0][0] >= 2 and (len(best) == 1 or best[1][0] < best[0][0]) else None


def _similar(a, b, same_day):
    """Am selben Tag genügt ein gemeinsamer Namensteil, sonst trifft er auch zwei Gegner mit gleichem Vornamen."""
    return a != b and shares_part(a, b) and (same_day or len(set(tokens(a)) & set(tokens(b))) > 1 or
                                             SequenceMatcher(None, a.lower(), b.lower()).ratio() > 0.85)


def doubles(rows):
    """
    Markt-Zeilen, die dasselbe Match womöglich ein zweites Mal führen: zwei Quellen, ein Spieler gleich, der andere ähnlich,
    höchstens ein Tag Abstand. Das Archiv kennt oft nur den Turnierstart, dann zählt die ganze Woche.
    """
    seen, out = defaultdict(list), set()
    for i, r in enumerate(rows):
        day = pd.Timestamp(r['match_date'] or r['tourney_date'])
        for a, b, won in ((r['winner_name'], r['loser_name'], 1), (r['loser_name'], r['winner_name'], 0)):
            seen[r['tour'], a, won].append((day, i, b))
    for group in seen.values():
        group.sort(key=lambda x: x[0])
        for n, (day, i, name) in enumerate(group):
            r = rows[i]
            start_only = r['source'] not in VENUES and r['match_date'] in ('', r['tourney_date'])
            for later, j, other in group[n + 1:]:
                gap, s = (later - day).days, rows[j]
                if gap > (6 if start_only else 1):
                    break
                if (r['source'] != s['source'] and (r['source'] in VENUES or s['source'] in VENUES)
                        and _similar(name, other, gap == 0)
                        and _level_words(r['tourney_name']) & _level_words(s['tourney_name'])):
                    out.add(max(i, j, key=lambda k: (rows[k]['source'] in VENUES, rows[k]['source'])))
    return out


def assign(rows, events):
    """ITF-Zeilen aus matches.csv (Dicts mit COLUMNS) bekommen klasse, runde, beleg und label (Bezeichnung von Kalshi)."""
    by_day, weeks = defaultdict(list), defaultdict(set)
    full, first = full_rounds(events), _first_day(events)
    big = {e['ausgabe'] for e in events if e['runde'] == 'R64'}
    for e in events:
        by_day[e['tour'], e['tourney'], _day(e)].append(e)
        if e['runde'] == 'R32':
            weeks[e['tour'], *_week(_day(e), e['tourney'])].add(e['ausgabe'])
    suspect, played, market = doubles(rows), defaultdict(list), []
    for i, r in enumerate(rows):
        r.update(klasse='', runde='', beleg='', label='')
        if r['source'] not in VENUES:
            continue
        market.append(r)
        e = _pick(r, by_day[r['tour'], r['tourney_name'], r['match_date']]) if r['source'] == 'kalshi' else None
        if i in suspect:
            r['klasse'] = DOUBLE
        elif e:
            r.update({k: e[k] for k in ('klasse', 'runde', 'beleg', 'label')})
        for name in (r['winner_name'], r['loser_name']):
            played[r['tour'], name].append(r)

    def near(r, name, step):
        """Matches von name am selben Ort in den Tagen davor (-1) oder danach (1), das nächste zuerst."""
        place, day = _level_words(r['tourney_name']), pd.Timestamp(r['match_date'])
        gap = [((pd.Timestamp(s['match_date']) - day).days * step, s) for s in played[r['tour'], name]]
        return [s for d, s in sorted(gap, key=lambda x: x[0]) if 0 < d <= PAUSE and place & _level_words(s['tourney_name'])]

    def still_in(r):
        """Einer der beiden hat hier gerade ein Hauptfeld-Match gewonnen, spielt also keine Qualifikation."""
        for name in (r['winner_name'], r['loser_name']):
            last = next((s for s in near(r, name, -1) if s['klasse'] == MAIN), None)
            if last and last['winner_name'] == name:
                return True
        return False

    for r in sorted((r for r in market if r['klasse'] in ('', UNCLEAR)), key=lambda r: r['match_date'], reverse=True):
        after = near(r, r['winner_name'], 1)
        b = after[0] if after else None
        editions = weeks.get((r['tour'], *_week(r['match_date'], r['tourney_name'])), set())
        before = BEFORE.get(b['runde']) if b else None
        if before and r['label'] in ('', before) and all(first[x, 'R32'] <= r['match_date'] for x in editions):
            r.update(klasse=MAIN, runde=before, beleg='Baum')
        elif still_in(r):
            r.update(klasse=UNCLEAR)
        elif b and (b['runde'] == 'R32' and not editions & big or b['klasse'] == QUALI):
            r.update(klasse=QUALI, beleg='Weg')
        elif (not r['label'] and editions and not editions & big
              and all((x, k) in full for x in editions for k in FULL)
              and all(r['match_date'] < first[x, 'R16'] for x in editions)):
            r.update(klasse=QUALI, beleg='Feld voll')
        else:
            r.update(klasse=UNCLEAR)
    for r in rows:
        if r['source'] not in VENUES:
            known = MAIN if r['round'] in ARCHIVE_MAIN else QUALI if r['round'].startswith('Q') else UNCLEAR
            r.update(klasse=known, runde=r['round'] if known == MAIN else '', beleg='Quelle' if known != UNCLEAR else '')
    return rows


def _tier(name):
    found = re.search(r'\b[MW]\d{2,3}\b', name)
    return found[0] if found else ''


def check(events, archive):
    """
    Klasse und Runde gegen das Archiv: Counter (klasse, runde, Archiv-Runde oder '' = dort nicht gefunden), die
    Widersprüche und die verglichenen Matches. Nur Ausgaben, die das Archiv nachweislich führt. Es enthält 2025 und 2026 keine ITF-Qualifikation.
    """
    known, hits = defaultdict(list), Counter()
    for r in archive:
        known[r['tour'], frozenset((_key(r['winner_name']), _key(r['loser_name'])))].append(
            (pd.Timestamp(r['tourney_date'], tz='UTC'), _tier(r['tourney_name']), r['round']))
    found = []
    for e in events:
        rounds = [k for d, tier, k in known[e['tour'], frozenset((_key(e['winner']), _key(e['loser'])))]
                  if -2 <= (e['start'] - d).days <= 9 and tier == _tier(e['tourney'])]
        found.append(rounds[0] if len(rounds) == 1 else '')
        hits[e['ausgabe']] += len(rounds) == 1
    pairs = [(e, k) for e, k in zip(events, found) if hits[e['ausgabe']] >= ARCHIVED]
    wrong = [(e, k) for e, k in pairs if k and (e['klasse'] == QUALI or e['runde'] not in ('', k))]
    return Counter((e['klasse'], e['runde'], k) for e, k in pairs), wrong, [e for e, _ in pairs]


def check_rule(events, share=0.1, seed=160):
    """
    Gegenprobe für Zeilen ohne Kalshi-Match: Ein zufälliger Teil der Kalshi-Matches zählt als nur bei Polymarket geführt und
    wird ohne seine Bezeichnung eingeordnet. Counter (klasse mit allen Matches, runde, klasse aus der Regel).
    """
    known = classify([dict(e) for e in events])
    hidden = set(random.Random(seed).sample(range(len(known)), int(len(known) * share)))
    rows = assign([{'tour': e['tour'], 'level': 'itf', 'tourney_name': e['tourney'], 'tourney_date': _day(e),
                    'match_date': _day(e), 'round': '', 'winner_name': e['winner'], 'loser_name': e['loser'],
                    'source': 'polymarket' if i in hidden else 'kalshi'} for i, e in enumerate(known)],
                  classify([dict(e) for i, e in enumerate(known) if i not in hidden]))
    return Counter((known[i]['klasse'], known[i]['runde'], rows[i]['klasse']) for i in hidden)


def _players(d):
    """Eine Zeile je Spieler und Match, nach Datum."""
    return pd.concat([d[['tour', c, 'tag', 'klasse']].rename(columns={c: 'name'}) for c in ('winner_name', 'loser_name')]
                     ).sort_values('tag', kind='stable')


def _first(df, year, window):
    """Erster Auftritt je Name, wenn er im Fenster des Jahres liegt."""
    first = _players(df).drop_duplicates(['tour', 'name'])
    return first[first['tag'].between(f'{year}{window[0]}', f'{year}{window[1]}')]


def new_names(df, year, window, drop, first=None):
    """
    Namen je Tour, die im Fenster des Jahres zum ersten Mal vorkommen. drop: Klassen der ITF-Matches, die auch für alle
    Jahre vorher entfallen, damit jedes Jahr gleich abgedeckt ist. first: nur Namen, deren erster Auftritt so eingeordnet
    ist ('' steht für Challenger und Haupttour).
    """
    new = _first(df[~df['klasse'].isin(drop)], year, window)
    return (new if first is None else new[new['klasse'].isin(first)]).groupby('tour').size().to_dict()


def origin(df, year, window):
    """Neue Namen je Tour danach, wo sie im Fenster gespielt haben. Klasse '' ist Challenger oder Haupttour."""
    new = pd.MultiIndex.from_frame(_first(df, year, window)[['tour', 'name']])
    p = _players(df[df['tag'].between(f'{year}{window[0]}', f'{year}{window[1]}')])
    kinds = p[pd.MultiIndex.from_frame(p[['tour', 'name']]).isin(new)].groupby(['tour', 'name'])['klasse'].agg(set)
    label = kinds.map(lambda k: 'nur ITF-Qualifikation' if k == {QUALI} else 'auch ITF-Hauptfeld' if MAIN in k else
                      'Challenger oder Haupttour' if '' in k else 'mit unklaren Matches')
    return label.groupby('tour').value_counts().unstack(fill_value=0)


def load_events(history=os.path.join(HISTORY_DIR, 'kalshi.parquet'), rounds=ROUNDS_PATH):
    k = pd.read_parquet(history, columns=['event_id', 'tour', 'level', 'tourney', 'start_time_utc', 'player_a',
                                          'player_b', 'winner'])
    k = k[(k['level'] == 'itf') & k['winner'].isin(['a', 'b']) & k['tour'].isin(['atp', 'wta'])]
    label = pd.read_parquet(rounds, columns=['event_id', 'label']).set_index('event_id')['label']
    start, label = pd.to_datetime(k['start_time_utc'], utc=True), k['event_id'].map(label).fillna('')
    won = k['winner'] == 'a'
    return [dict(zip(('event_id', 'tour', 'tourney', 'start', 'winner', 'loser', 'label'), v)) for v in zip(
        k['event_id'], k['tour'], k['tourney'].fillna(''), start, k['player_a'].where(won, k['player_b']).str.strip(),
        k['player_b'].where(won, k['player_a']).str.strip(), label)]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    p.add_argument('--matches', default=os.path.join('data', 'matches.csv'))
    p.add_argument('--history', default=HISTORY_DIR, help='Ordner mit kalshi.parquet und kalshi_rounds.parquet')
    p.add_argument('--years', default='2022-2026')
    p.add_argument('--window', default='0601-1115', help='MMTT-MMTT')
    p.add_argument('--output', default=os.path.join('data', 'round_audit.csv'))
    args = p.parse_args(argv)
    if os.path.exists(args.output):
        sys.exit(f'{args.output} existiert schon, bitte anderen Pfad wählen (nichts überschrieben)')
    first, last = map(int, args.years.split('-'))
    window = args.window.split('-')
    events = classify(load_events(*(os.path.join(args.history, f) for f in ('kalshi.parquet', 'kalshi_rounds.parquet'))))
    df = pd.read_csv(args.matches, usecols=COLUMNS, dtype=str, keep_default_na=False)
    df['tag'] = df['match_date'].where(df['match_date'] != '', df['tourney_date'])
    itf = (df['level'] == 'itf') & ~df['tourney_name'].str.contains(TEAM)
    print(f"Ohne {((df['level'] == 'itf') & ~itf).sum()} Matches aus Teamwettbewerben, die als ITF geführt sind\n")
    rows = assign(df.loc[itf & (df['tag'] >= '20260601'), COLUMNS].to_dict('records'), events)
    out = pd.DataFrame(rows, index=df.index[itf & (df['tag'] >= '20260601')])
    df['klasse'] = ''
    known = df['round'].isin(ARCHIVE_MAIN)
    df.loc[itf, 'klasse'] = known.map({True: MAIN, False: UNCLEAR})
    df.loc[itf & df['round'].str.startswith('Q') & ~known, 'klasse'] = QUALI
    df.loc[out.index, 'klasse'] = out['klasse']

    # Den Zeitraum begrenzen die Quellen: Kalshi führt ITF erst ab April 2026, das Archiv endet Anfang Juni 2026
    seen, wrong, compared = check(events, df[itf & (df['source'] == 'sackmann') & (df['tag'] >= '20260301')].to_dict('records'))
    days = [_day(e) for e in compared]
    print(f"Prüfung am Archiv, {len({e['ausgabe'] for e in compared})} Turniere von {min(days, default='-')} bis "
          f"{max(days, default='-')} (Klasse, abgeleitete Runde, Runde im Archiv):")
    for k, n in sorted(seen.items()):
        print(f"  {k[0]} | {k[1] or '-'} | {k[2] or 'nicht gefunden'}: {n}")
    print(f'  Widersprüche: {len(wrong)} von {sum(n for k, n in seen.items() if k[2] and k[0] != UNCLEAR)} gefundenen')
    for e, k in wrong:
        print(f"    {e['tourney']} {e['start']:%Y-%m-%d} {e['label'] or '-'} {e['klasse']} {e['runde'] or '-'}, Archiv {k}")
    print('\nGegenprobe für Zeilen ohne Kalshi-Match (Klasse und Runde mit allen Matches, Klasse aus der Regel):')
    for k, n in sorted(check_rule(events).items()):
        print(f"  {k[0]} {k[1] or '-'} -> {k[2]}: {n}")
    inside = df['tag'].str[4:].between(*window) & df['tag'].str[:4].between(str(first), str(last))
    part = df[itf & inside]
    print(f'\nITF-Matches {window[0]} bis {window[1]}:')
    print(part.groupby(['tour', part['tag'].str[:4], 'klasse']).size().unstack(fill_value=0).reindex(
        columns=CLASSES, fill_value=0).assign(gesamt=lambda t: t.sum(axis=1)).to_string())
    print('\nLetztes Jahr nach Quelle und Monat:')
    now = part[part['tag'].str[:4] == str(last)]
    print(now.groupby(['tour', 'source', 'klasse']).size().unstack(fill_value=0).to_string())
    print(now.groupby(['tour', now['tag'].str[:6], 'klasse']).size().unstack(fill_value=0).to_string())
    print('\nNeue Namen im selben Fenster:')
    for title, *how in (('alle Matches (Maß aus #41)', []),
                        ('erster Auftritt im ITF-Hauptfeld', [QUALI, UNCLEAR, DOUBLE], [MAIN]),
                        ('erster Auftritt im ITF-Hauptfeld, Unklares mitgezählt', [QUALI], [MAIN, UNCLEAR, DOUBLE]),
                        ('erster Auftritt bei Challenger oder Haupttour', [QUALI, UNCLEAR, DOUBLE], [''])):
        print(f'  {title}: ' + ', '.join(f'{y} {new_names(df, y, window, *how)}' for y in range(first, last + 1)))
    print(f'\nHerkunft der neuen Namen {last}:\n{origin(df, last, window).to_string()}')
    out.to_csv(args.output, index=False)
    print(f'\n{len(out)} Zeilen -> {args.output}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
