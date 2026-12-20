"""Vor dem Match festgelegte Belastungsfälle aus #133. Nur Diagnostik, keine Modellmerkmale."""
from collections import defaultdict, deque
import math

import pandas as pd

from ..data_loader import records
from ..elo import is_retired, is_walkover
from .experiment import DEV


CASES = ('recovery', 'condition', 'marathon', 'week', 'title')
_UNKNOWN = (None,) * len(CASES)
_FIELDS = ['tour', 'tourney_id', 'level', 'round', 'player_a', 'player_b', 'label', 'score', 'status', 'minutes',
           'date', 'match_date', 'tourney_date', *[s + k for s in ('w_', 'l_') for k in ('svpt', '1stWon', '2ndWon')]]


def _positive_number(value):
    try:
        x = float(value)
    except (ValueError, TypeError):
        return None
    return x if math.isfinite(x) and x > 0 else None


def _serve(m, side):
    """Gewonnene und gespielte Aufschlagpunkte, nur bei vollständiger, plausibler Angabe."""
    try:
        n, first, second = (float(m[side + col]) for col in ('svpt', '1stWon', '2ndWon'))
    except (TypeError, ValueError, KeyError):
        return None
    if math.isfinite(n) and n > 0 and min(first, second) >= 0 and 0 < first + second <= n:
        return first + second, n
    return None


class _Player:
    def __init__(self):
        self.last = None
        self.week = deque()
        self.serves = deque(maxlen=10)

    def flags(self, day, event):
        if self.last is None:
            return _UNKNOWN
        prev, reliable, minutes, title, previous_event, drop = self.last
        gap = (day - prev).days
        if not reliable or gap <= 0:
            return _UNKNOWN
        marathon = week = condition = False
        if gap <= 2:
            marathon = None if minutes is None else minutes >= 180
            recent = [known for date, known in self.week if (day - date).days <= 7]
            # Vier bestätigte Einsätze genügen. Unklare Tage dürfen den Ausschlag nicht geben.
            week = True if sum(recent) >= 4 else (False if len(recent) < 4 else None)
            condition = drop
        comeback = False
        if gap <= 3 and title:
            comeback = event != previous_event if pd.notna(event) and pd.notna(previous_event) else None
        components = (marathon, week, comeback)
        heavy = True if any(components) else (None if None in components else False)
        return heavy, condition, *components

    def update(self, m, won, reliable, retired):
        day = m['date']
        while self.week and (day - self.week[0][0]).days > 7:
            self.week.popleft()
        self.week.append((day, reliable))
        serve = None if retired else _serve(m, 'w_' if won else 'l_')
        # Vergleichswert OHNE dieses Match. Auch ein Match ohne Stats belegt einen Platz.
        previous = [s for s in self.serves if s is not None]
        drop = None
        if serve is not None and len(previous) >= 5 and self.last[0] < day:
            wins, points = map(sum, zip(*previous))
            # Mindestens zehn Prozentpunkte, ohne Rundungsfehler an der Grenze.
            drop = 10 * (wins * serve[1] - serve[0] * points) >= points * serve[1]
        self.serves.append(serve)
        self.last = (day, reliable, _positive_number(m.get('minutes')),
                     won and str(m.get('round')).upper() == 'F', m.get('tourney_id'), drop)


def _classify(a, b):
    if a is None or b is None:
        return 'unknown'
    if a and b:
        return 'both'
    return 'a' if a else 'b' if b else 'neither'


def cases(matches):
    """Eine Zeile pro gespieltem Dev-Haupttourmatch, Index wie in prepare_matches.

    Vergangene Spiele aller Level zählen. Ein fehlender oder durch die Runden
    korrigierter Matchtag reicht für einen Tagesabstand nicht aus (#73).
    """
    if not matches.index.is_unique or not matches['date'].is_monotonic_increasing:
        raise ValueError('Eindeutiger Index und chronologische Reihenfolge erforderlich')
    dates = pd.to_datetime(matches['match_date'].astype(str).str[:8], format='%Y%m%d', errors='coerce')
    starts = pd.to_datetime(matches['tourney_date'].astype(str).str[:8], format='%Y%m%d', errors='coerce')
    known = dates.eq(matches['date']) & starts.notna() & dates.ne(starts)
    players = defaultdict(_Player)
    out, indices = [], []
    for i, real, m in zip(matches.index, known, records(matches, _FIELDS)):
        day = m['date']
        if day.year > DEV[1]:
            break
        if is_walkover(m):
            continue
        a, b = (players[m['tour'], m['player_' + s]] for s in ('a', 'b'))
        if day.year >= DEV[0] and m['level'] == 'main':
            indices.append(i)
            if real:
                left, right = a.flags(day, m['tourney_id']), b.flags(day, m['tourney_id'])
                out.append([_classify(x, y) for x, y in zip(left, right)])
            else:
                out.append(['unknown'] * len(CASES))
        # Ergebnis, Dauer und Punktstatistik erst nach der Einteilung verarbeiten.
        retired = is_retired(m)
        a.update(m, m['label'] == 1, real, retired)
        b.update(m, m['label'] == 0, real, retired)
    return pd.DataFrame(out, index=indices, columns=CASES)
