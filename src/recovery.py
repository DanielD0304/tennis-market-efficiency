"""Belastung aus früheren Matches, Erholung und persönliche Reaktion (#127).

Tagesauflösung wie in features.py (#73). Die gewichtete Punktzahl ist ein
Belastungsindikator und keine physiologische Messung.
"""
import math
from collections import defaultdict, deque

RECOVERY_FEATURES = ['load_points', 'load_contested', 'load_coverage', 'load_short_rest',
                     'final_7d', 'title_7d', 'load_sensitivity', 'load_effect']
WINDOW = 7
HALF_LIFE = 3.0
HIGH_LOAD = 160.0   # gewichtete Punkte ohne Asse und Doppelfehler
PRIOR = 12.0
NAN = float('nan')


class _Workload:
    def __init__(self):
        self.week = deque()
        self.residuals = deque(maxlen=80)

    def load(self, date):
        points = contested = count = known = short = final = title = 0
        for day, total, played, finalist, won in self.week:
            gap = (date - day).days
            if gap > WINDOW:
                continue
            count += 1
            short += int(gap <= 1)
            final |= finalist
            title |= finalist and won
            if total is not None:
                known += 1
                points += total
                contested += played * 0.5 ** (gap / HALF_LIFE)
        if known < count:
            points = contested = NAN
        return points, contested, known / count if count else NAN, short, int(final), int(title)

    def values(self, date):
        row = self.load(date)
        n = len(self.residuals)
        heavy = sum(flag for flag, _ in self.residuals)
        if not 0 < heavy < n:
            return *row, NAN, NAN
        # Steigung mit freiem Achsenabschnitt und Ridge-Prior Richtung null.
        total = sum(r for _, r in self.residuals)
        after = sum(r for flag, r in self.residuals if flag)
        sensitivity = (after - heavy * total / n) / (PRIOR + heavy * (1 - heavy / n))
        return *row, sensitivity, sensitivity * row[1] / HIGH_LOAD

    def observe(self, date, total, played, finalist, won, residual):
        while self.week and (date - self.week[0][0]).days > WINDOW:
            self.week.popleft()
        # Das Ergebnis gehört zur Belastung VOR diesem Match.
        load = self.load(date)[1]
        if math.isfinite(load) and math.isfinite(residual):
            self.residuals.append((load >= HIGH_LOAD, residual))
        self.week.append((date, total, played, finalist, won))


class RecoveryState:
    def __init__(self):
        self.players = defaultdict(_Workload)

    def values(self, tour, a, b, date):
        return self.players[tour, a].values(date), self.players[tour, b].values(date)

    def update(self, tour, winner, loser, date, residual, sw, sl, rnd):
        total = played = None
        if sw is not None and sl is not None:
            total = sw.points + sl.points
            played = sw.contested + sl.contested
        final = str(rnd).upper() == 'F'
        self.players[tour, winner].observe(date, total, played, final, True, residual)
        self.players[tour, loser].observe(date, total, played, final, False, -residual)
