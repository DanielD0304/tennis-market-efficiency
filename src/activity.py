"""
Inaktivität und Comeback (#48): Feature-Gruppen 'activity' und 'elop' für feature_groups.py.

activity: wie oft ein Spieler zuletzt gespielt hat, die längste Lücke im letzten Jahr, Stand seit der Rückkehr aus
einer Pause von mindestens RETURN_DAYS Tagen (Tage, Matches, Ergebnis minus Elo2-Erwartung), ob er sein letztes
angesetztes Match per W/O abgegeben hat, Aufgaben im letzten Jahr und eine Rating-Unsicherheit im Glicko-Stil
(wächst mit Tagen ohne Match, sinkt mit jedem Match).

elop: Elo2 mit Abschlag und größerem K nach einer Pause (PauseElo). Die Startwerte in PAUSE_PARAMS sind nicht
getunt; gewählt wird nur auf Daten vor 2020 mit `python -m src.activity` (wie ELO2_PARAMS in elo.py).

Wie in features.py gilt: values() liest nur den Stand VOR dem Match, update()/walkover() schreiben das Match danach
ein. W/O ist kein gespieltes Match und zählt nirgends als Match, nur als abgegebenes Match des Verlierers.
Alle Tagesangaben laufen über das Datum aus chronology.match_dates: bei Sackmann-Zeilen ohne echtes Matchdatum ist
das der Turnierstart (#73), Lücken innerhalb eines Turniers sind dann 0 Tage.
"""
import math
from collections import defaultdict, deque
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .elo import ELO2_INPUT_COLUMNS, Elo2, _best_of, _surface, best_of_5, expected, is_retired, is_walkover, \
    k_538

ACTIVITY_WINDOWS = (30, 90, 365)
YEAR_DAYS = 365
RETURN_DAYS = 60             # ab dieser Lücke gilt das nächste Match als Rückkehr
RD_MAX = 350.0               # Unsicherheit eines neuen Spielers (Glicko-Startwert)
RD_MIN = 30.0
RD_DAILY = 12.0              # Zuwachs je Tag ohne Match: RD^2 += RD_DAILY^2 * Tage (nach ~2 Jahren wieder RD_MAX)
GLICKO_Q = math.log(10) / 400

ACTIVITY_FEATURES = [f'act_{d}d' for d in ACTIVITY_WINDOWS] + [
    'act_gap_365', 'comeback_days', 'comeback_matches', 'comeback_res', 'wo_last', 'wo_days', 'retire_365',
    'rating_rd']
ELOP_FEATURES = ['elop']
ELOP_MATCH_FEATURES = ['elop_prob_a']
_NAN = float('nan')


@dataclass(frozen=True)
class PauseParams:
    days: int = RETURN_DAYS      # ab dieser Lücke greifen Abschlag und K-Bonus
    penalty: float = 50.0        # Elo-Abzug je Jahr Pause (höchstens ein Jahr), bei der Rückkehr eingerechnet
    k_boost: float = 1.0         # K * (1 + k_boost) für die ersten boost_matches Matches nach der Rückkehr
    boost_matches: int = 5


PAUSE_PARAMS = PauseParams()     # Startwerte ohne Tuning (#48), Wahl nur auf Daten vor 2020

PAUSE_GRID = {
    'penalty': (0.0, 25.0, 50.0, 100.0),
    'k_boost': (0.0, 0.5, 1.0, 2.0),
    'boost_matches': (3, 5, 10),
}


def _num(value, default=_NAN):
    try:
        v = float(value)
    except (TypeError, ValueError):
        return default
    return default if math.isnan(v) else v


def _days(later, earlier):
    return (later - earlier).days


class _Act:
    __slots__ = ('dates', 'before', 'retires', 'last_date', 'return_date', 'n_return', 'res_sum', 'res_n',
                 'wo_last', 'wo_date', 'rd', 'rd_date')

    def __init__(self):
        self.dates = deque()       # Daten der gespielten Matches im letzten Jahr (bezogen auf das letzte Update)
        self.before = None         # jüngstes gespieltes Match, das aus dem Jahresfenster gefallen ist
        self.retires = deque()     # Daten eigener Aufgaben im letzten Jahr
        self.last_date = None
        self.return_date = None    # erstes Match nach der letzten Pause >= RETURN_DAYS
        self.n_return = 0
        self.res_sum = 0.0
        self.res_n = 0
        self.wo_last = 0           # letztes angesetztes Match per W/O abgegeben?
        self.wo_date = None
        self.rd = RD_MAX
        self.rd_date = None


def _rd_at(x, date):
    """Unsicherheit am Tag date: wächst mit den Tagen seit dem letzten Match, höchstens RD_MAX."""
    if x.rd_date is None:
        return RD_MAX
    return min(math.sqrt(x.rd ** 2 + RD_DAILY ** 2 * max(_days(date, x.rd_date), 0)), RD_MAX)


def _g(rd):
    return 1 / math.sqrt(1 + 3 * GLICKO_Q ** 2 * rd ** 2 / math.pi ** 2)


def _longest_gap(x, date):
    """Längste Lücke in Tagen in den YEAR_DAYS Tagen vor date (bis zum Matchtag selbst), NaN ohne Vorgeschichte."""
    if x.last_date is None:
        return _NAN
    start = date - pd.Timedelta(days=YEAR_DAYS)
    history = ([x.before] if x.before is not None else []) + list(x.dates)
    inside = sorted(d for d in history if start <= d <= date)
    seq = ([start] if any(d < start for d in history) else []) + inside + [date]
    return float(max(_days(b, a) for a, b in zip(seq, seq[1:]))) if len(seq) > 1 else 0.0


def activity_values(x, date):
    """Werte in der Reihenfolge von ACTIVITY_FEATURES aus dem Stand VOR dem Match."""
    counts = [sum(1 for d in x.dates if 0 <= _days(date, d) <= w) for w in ACTIVITY_WINDOWS]
    if x.last_date is not None and _days(date, x.last_date) >= RETURN_DAYS:
        comeback = [0.0, 0.0, _NAN]          # dieses Match ist die Rückkehr
    elif x.return_date is None:
        comeback = [_NAN, _NAN, _NAN]
    else:
        comeback = [float(_days(date, x.return_date)), float(x.n_return),
                    x.res_sum / x.res_n if x.res_n else _NAN]
    wo_days = float(_days(date, x.wo_date)) if x.wo_date is not None else _NAN
    retires = sum(1 for d in x.retires if 0 <= _days(date, d) <= YEAR_DAYS)
    return counts + [_longest_gap(x, date)] + comeback + [float(x.wo_last), wo_days, retires, _rd_at(x, date)]


def _prune(dq, date):
    dropped = None
    while dq and _days(date, dq[0]) > YEAR_DAYS:
        dropped = dq.popleft()
    return dropped


def _played(x, date, res, retired_self, rd_new):
    if x.last_date is not None and _days(date, x.last_date) >= RETURN_DAYS:
        x.return_date, x.n_return, x.res_sum, x.res_n = date, 0, 0.0, 0
    if x.return_date is not None:
        x.n_return += 1
        if res == res:
            x.res_sum += res
            x.res_n += 1
    x.dates.append(date)
    dropped = _prune(x.dates, date)
    if dropped is not None:
        x.before = dropped
    if retired_self:
        x.retires.append(date)
    _prune(x.retires, date)
    x.last_date = date
    x.wo_last = 0
    x.rd, x.rd_date = rd_new, date


class PauseElo(Elo2):
    """
    Elo2 (Gesamt und Untergrund, K im 538-Stil) mit zwei Änderungen nach einer Pause von mindestens pause.days Tagen:
    Bei der Rückkehr sinken alle Ratings des Spielers um pause.penalty je Jahr Pause (höchstens ein Jahr), und seine
    nächsten pause.boost_matches Matches zählen mit K * (1 + pause.k_boost).
    """

    def __init__(self, params=None, pause=PAUSE_PARAMS):
        super().__init__(params)
        self.pause = pause
        self.last = {}                     # (Tour, Spieler) -> Datum des letzten gespielten Matches
        self.boost = defaultdict(int)      # (Tour, Spieler) -> verbleibende Matches mit K-Bonus
        self.surfaces = defaultdict(set)   # (Tour, Spieler) -> Untergründe mit eigenem Rating

    def penalty(self, tour, player, date):
        last = self.last.get((tour, player))
        if last is None or date is None:
            return 0.0
        gap = _days(date, last)
        return self.pause.penalty * min(gap, YEAR_DAYS) / YEAR_DAYS if gap >= self.pause.days else 0.0

    def mix_at(self, tour, player, surface, date):
        """Mix-Rating am Tag date, ein fälliger Abschlag schon abgezogen (der Stand selbst ändert sich nicht)."""
        return self.rating(tour, player, surface)[2] - self.penalty(tour, player, date)

    def prob_at(self, tour, a, b, surface, best_of, date):
        p = expected(self.mix_at(tour, a, surface, date), self.mix_at(tour, b, surface, date))
        return float(best_of_5(p)) if self.p(tour).bo5 and best_of == 5 else p

    def play(self, tour, winner, loser, surface, date, retired=False):
        par = self.p(tour)
        mult = {}
        for pl in (winner, loser):
            key = (tour, pl)
            last = self.last.get(key)
            if last is not None and date is not None and _days(date, last) >= self.pause.days:
                pen = self.penalty(tour, pl, date)
                self.overall[key] = self.overall.get(key, par.start) - pen
                for s in self.surfaces[key]:
                    self.surface[(tour, s, pl)] -= pen
                self.boost[key] = self.pause.boost_matches
            m = par.ret_weight if retired else 1.0
            if self.boost[key] > 0:
                m *= 1 + self.pause.k_boost
                self.boost[key] -= 1
            mult[pl] = m
            self.last[key] = date
        w, l = (tour, winner), (tour, loser)
        ew, el = self.overall.get(w, par.start), self.overall.get(l, par.start)
        delta = 1 - expected(ew, el)
        self.overall[w] = ew + mult[winner] * k_538(self.n[w], par.c, par.o, par.s) * delta
        self.overall[l] = el - mult[loser] * k_538(self.n[l], par.c, par.o, par.s) * delta
        self.n[w] += 1
        self.n[l] += 1
        if surface:
            sw, sl = (tour, surface, winner), (tour, surface, loser)
            rw, rl = self.surface.get(sw, par.start), self.surface.get(sl, par.start)
            delta = 1 - expected(rw, rl)
            self.surface[sw] = rw + mult[winner] * k_538(self.n_surface[sw], par.c, par.o, par.s) * delta
            self.surface[sl] = rl - mult[loser] * k_538(self.n_surface[sl], par.c, par.o, par.s) * delta
            self.n_surface[sw] += 1
            self.n_surface[sl] += 1
            self.surfaces[w].add(surface)
            self.surfaces[l].add(surface)


class ActivityState:
    """Stand für 'activity' und 'elop' (pro Tour getrennt), wird von feature_groups.GroupState benutzt."""

    def __init__(self, groups, pause=PAUSE_PARAMS):
        self.with_activity = 'activity' in groups
        self.elo = PauseElo(pause=pause) if 'elop' in groups else None
        self.players = defaultdict(_Act)   # (Tour, Name) -> Stand

    def activity(self, tour, a, b, date):
        return activity_values(self.players[(tour, a)], date), activity_values(self.players[(tour, b)], date)

    def elop(self, tour, a, b, date, surface, best_of):
        e = self.elo
        prob = e.prob_at(tour, a, b, surface or None, best_of, date)
        return prob, [e.mix_at(tour, a, surface or None, date)], [e.mix_at(tour, b, surface or None, date)]

    def update(self, m, tour, a, b, a_won, date, surface, retired):
        if self.with_activity:
            xa, xb = self.players[(tour, a)], self.players[(tour, b)]
            p_a = _num(m.get('elo2_prob_a'))
            res_a = (1.0 if a_won else 0.0) - p_a
            rd_a, rd_b = _rd_at(xa, date), _rd_at(xb, date)   # beide vor dem Einschreiben
            q = 0.5 if p_a != p_a else min(max(p_a, 0.01), 0.99)
            new = []
            for rd, rd_opp in ((rd_a, rd_b), (rd_b, rd_a)):
                d2 = 1 / (GLICKO_Q ** 2 * _g(rd_opp) ** 2 * q * (1 - q))
                new.append(max(1 / math.sqrt(1 / rd ** 2 + 1 / d2), RD_MIN))
            # Bei RET/DEF gibt immer der Verlierer auf
            _played(xa, date, res_a, retired and not a_won, new[0])
            _played(xb, date, -res_a, retired and a_won, new[1])
        if self.elo is not None:
            winner, loser = (a, b) if a_won else (b, a)
            self.elo.play(tour, winner, loser, surface or None, date, retired)

    def walkover(self, tour, a, b, a_won, date):
        """Kampfloser Sieg: nur der Verlierer hat sein angesetztes Match abgegeben, sonst zählt nichts."""
        if self.with_activity:
            x = self.players[(tour, b if a_won else a)]
            x.wo_last, x.wo_date = 1, date


# ------------------------------------------------------------------ Tuning (nur Daten vor 2020)

def pause_elo_probs(df, params=None, pause=PAUSE_PARAMS):
    """Siegwahrscheinlichkeit des Siegers laut PauseElo VOR jedem Match (Index wie df), W/O ohne Einschreiben."""
    from .chronology import chronological, match_dates
    from .data_loader import records
    ordered = chronological(df)
    dates = match_dates(ordered)
    tours = ordered['tour'].fillna('atp') if 'tour' in ordered.columns else pd.Series('atp', index=ordered.index)
    elo = PauseElo(params, pause)
    out = np.empty(len(ordered))
    for i, (row, tour, date) in enumerate(zip(records(ordered, ELO2_INPUT_COLUMNS), tours, dates)):
        surface = _surface(row)
        out[i] = elo.prob_at(tour, row['winner_name'], row['loser_name'], surface, _best_of(row), date)
        if not is_walkover(row):
            elo.play(tour, row['winner_name'], row['loser_name'], surface, date, is_retired(row))
    return pd.Series(out, index=ordered.index).loc[df.index]


def tune_pause(df, eval_from, eval_to, grid=PAUSE_GRID, log=print):
    """
    Grid über PauseParams (Elo2-Parameter aus ELO2_PARAMS): Log Loss auf den gespielten Matches eval_from..eval_to
    (Jahre, inklusive), daneben der Log Loss nur auf Rückkehr-Matches. df darf nur Matches bis eval_to enthalten.
    """
    from itertools import product

    from .chronology import match_dates
    dates = match_dates(df)
    years = dates.dt.year
    assert years.max() <= eval_to, "Tuning darf keine Daten nach eval_to sehen"
    played = ~df.apply(is_walkover, axis=1)
    mask = ((years >= eval_from) & (years <= eval_to) & played).to_numpy()
    rows = []
    for penalty, k_boost, boost_matches in product(grid['penalty'], grid['k_boost'], grid['boost_matches']):
        pause = PauseParams(penalty=penalty, k_boost=k_boost, boost_matches=boost_matches)
        p = pause_elo_probs(df, pause=pause).to_numpy()
        ll = -np.log(np.clip(p, 1e-15, 1))
        rows.append({'penalty': penalty, 'k_boost': k_boost, 'boost_matches': boost_matches,
                     'log_loss': float(ll[mask].mean()), 'n': int(mask.sum())})
        log(f"  penalty={penalty:g} k_boost={k_boost:g} boost_matches={boost_matches}: {rows[-1]['log_loss']:.4f}")
    return pd.DataFrame(rows).sort_values('log_loss').reset_index(drop=True)


def main(argv=None):
    import argparse

    from .data_loader import load_matches

    ap = argparse.ArgumentParser(description="Pausen-Parameter für die Gruppe elop wählen (nur Daten vor 2020)")
    ap.add_argument('--tour', default='atp')
    ap.add_argument('--data-start', type=int, default=2015)
    ap.add_argument('--eval-from', type=int, default=2017)
    ap.add_argument('--eval-to', type=int, default=2019)
    ap.add_argument('--no-refresh', action='store_true')
    args = ap.parse_args(argv)
    if args.eval_to >= 2020:
        raise SystemExit("Parameter nur auf Daten vor 2020 wählen (--eval-to <= 2019)")
    df = load_matches(first_year=args.data_start, last_year=args.eval_to, refresh=not args.no_refresh,
                      tour=args.tour)
    result = tune_pause(df, args.eval_from, args.eval_to)
    print(result.head(15).to_string(index=False, float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
