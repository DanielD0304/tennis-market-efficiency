"""
Kaltstart für Elo2 (#50): Start-Rating eines neuen Spielers aus dem Kontext seines ersten Auftritts statt 1500.

Kontext beim ersten gespielten Match (alles vor dem Match bekannt):
  - Level (main, challenger, itf) und ob es eine Qualifikationsrunde ist (Runde Q1, Q2, ...),
  - Rang zum Zeitpunkt des Matches (Sackmann: Rang am Turnierstart; fehlt oft bei ITF),
  - Alter am Matchtag (Turnierstart, wenn das Matchdatum fehlt, wie überall, #73).

Die Abbildung Kontext -> Start lernt sich selbst, nur aus früheren Spielern (StartModel): Erreicht ein Spieler sein
COLD_TARGET_MATCHES-tes Match, wird sein Gesamt-Elo2 danach das Ziel für seinen Debüt-Kontext (Ridge-Regression,
Prior 1500). Spätere Debütanten bekommen die Vorhersage als Start. So sieht kein Start ein späteres Match. Live
fehlt der Pfad noch: predict.py gibt Level, Runde, Rang und Geburtsdatum nicht an den FeatureBuilder weiter (siehe
docs/DETAILS.md, Kaltstart). Unter COLD_MIN_SAMPLES Zielen pro Tour bleibt es bei 1500.

Bekannte Verzerrung: Wer COLD_TARGET_MATCHES erreicht, ist im Mittel besser als wer vorher aufhört; das Ziel liegt
dadurch eher zu hoch. Die Ridge-Schrumpfung Richtung 1500 dämpft das, gemessen wird es mit `python -m src.cold_start`.

Nur auf Anforderung: als Feature-Gruppe 'cold' (feature_groups.py, Variante 'gbdt.cold') mit einem eigenen Elo2 neben
dem Standard-Elo2. Standard-Elo2, das Standard-gbdt und der Live-Pfad bleiben unverändert.

Die Konstanten sind Startwerte ohne Tuning. Gewählt werden sie, wenn überhaupt, nur auf Daten vor 2020:
    python -m src.cold_start --tour atp --no-refresh          # Elo2 gegen Elo2 mit Kaltstart, 2017-2019
    python -m src.cold_start --tour atp --no-refresh --grid   # dazu ein kleines Grid über Ziel und Ridge
"""
import math

import numpy as np
import pandas as pd

from .elo import Elo2, best_of_5, expected, is_retired, is_slam, is_walkover

COLD_TARGET_MATCHES = 20   # nach so vielen Matches gilt das Gesamt-Elo2 eines Spielers als Ziel für seinen Start
COLD_RIDGE = 50.0          # Prior-Gewicht Richtung 1500, in Spieler-Äquivalenten
COLD_MIN_SAMPLES = 100     # so viele Ziele braucht eine Tour, bevor der Start von 1500 abweicht
COLD_CLIP = (1100.0, 2100.0)
AGE_REF, AGE_RANGE = 22.0, (15.0, 40.0)
LOG_RANK_REF = math.log(300)
MISSING_RANK = 9999        # wie evaluation.predictors.MISSING_RANK (fehlender Rang)
LEVELS = ('main', 'challenger', 'itf')

# Merkmale des Debüt-Kontexts: Zelle Level x (Qualifikation, Hauptfeld), log-Rang je Level, Rang fehlt je Level, Alter
FEATURE_NAMES = ([f'{lv}_{d}' for lv in LEVELS for d in ('q', 'md')] + [f'{lv}_log_rank' for lv in LEVELS]
                 + [f'{lv}_no_rank' for lv in LEVELS] + ['age', 'no_age'])
N_FEATURES = len(FEATURE_NAMES)
# Spalten, die die Gruppe 'cold' zusätzlich zu features.INPUT_COLUMNS liest (alle in predictors.MODEL_COLUMNS)
COLD_INPUT_COLUMNS = ['level', 'round', 'tourney_level']


def _float(value):
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(v) else v


def is_qualifying(round_):
    """Qualifikationsrunde Q1, Q2, ... (nicht QF, das Viertelfinale)."""
    r = str(round_ or '').strip().upper()
    return len(r) > 1 and r[0] == 'Q' and r[1:].isdigit()


def context(level, round_, rank, age):
    """Merkmalsvektor des Debüt-Kontexts (Reihenfolge FEATURE_NAMES). rank/age: None oder NaN, wenn unbekannt."""
    x = np.zeros(N_FEATURES)
    lv = LEVELS.index(level) if level in LEVELS else 0
    x[2 * lv + (0 if is_qualifying(round_) else 1)] = 1.0
    rank = _float(rank)
    if rank is not None and 0 < rank < MISSING_RANK:
        x[6 + lv] = math.log(rank) - LOG_RANK_REF
    else:
        x[9 + lv] = 1.0
    age = _float(age)
    if age is not None:
        x[12] = min(max(age, AGE_RANGE[0]), AGE_RANGE[1]) - AGE_REF
    else:
        x[13] = 1.0
    return x


class StartModel:
    """
    Ridge-Regression Kontext -> (Elo2 nach COLD_TARGET_MATCHES Matches) - 1500, aufsummiert über frühere Spieler.
    predict() gibt 1500 zurück, solange weniger als min_samples Ziele vorliegen.
    """

    def __init__(self, ridge=None, min_samples=None, base=1500.0):
        self.ridge = COLD_RIDGE if ridge is None else ridge
        self.min_samples = COLD_MIN_SAMPLES if min_samples is None else min_samples
        self.base = base
        self.xtx = np.zeros((N_FEATURES, N_FEATURES))
        self.xty = np.zeros(N_FEATURES)
        self.n = 0
        self._w = None

    def add(self, x, rating):
        self.xtx += np.outer(x, x)
        self.xty += x * (rating - self.base)
        self.n += 1
        self._w = None

    def weights(self):
        if self._w is None:
            self._w = np.linalg.solve(self.xtx + self.ridge * np.eye(N_FEATURES), self.xty)
        return self._w

    def predict(self, x):
        if self.n < self.min_samples:
            return self.base
        return float(min(max(self.base + float(x @ self.weights()), COLD_CLIP[0]), COLD_CLIP[1]))


class ColdElo2(Elo2):
    """
    Elo2 mit Start aus dem Debüt-Kontext. Vor jedem Match: values_for() (liest nur), danach observe_match().
    Gesamt- und Untergrund-Elo eines neuen Spielers beginnen beim selben Start.
    """

    def __init__(self, params=None, target=None, ridge=None, min_samples=None):
        super().__init__(params)
        self.target = COLD_TARGET_MATCHES if target is None else target
        self.ridge, self.min_samples = ridge, min_samples
        self.starts = {}    # (Tour, Spieler) -> Start-Rating
        self.pending = {}   # (Tour, Spieler) -> Debüt-Kontext, bis das Ziel erreicht ist
        self.models = {}    # Tour -> StartModel

    def model(self, tour):
        if tour not in self.models:
            self.models[tour] = StartModel(self.ridge, self.min_samples, self.p(tour).start)
        return self.models[tour]

    def start(self, tour, player):
        return self.starts.get((tour, player), self.p(tour).start)

    def is_new(self, tour, player):
        return (tour, player) not in self.starts and not self.n.get((tour, player), 0)

    def start_for(self, tour, player, x):
        """Start eines Spielers: gespeichert, oder für einen Neuling die Vorhersage aus seinem Kontext x."""
        if not self.is_new(tour, player):
            return self.start(tour, player)
        return self.model(tour).predict(x)

    def values_for(self, tour, a, b, surface, best_of, x_a, x_b):
        """(Gesamt, Mix, Start) für A und B und P(A gewinnt), Stand vor dem Match, ohne den Zustand zu ändern."""
        par = self.p(tour)
        out = []
        for player, x in ((a, x_a), (b, x_b)):
            if self.is_new(tour, player):
                s = self.model(tour).predict(x)
                out.append((s, s, s))
            else:
                overall, _, mix, _ = self.rating(tour, player, surface)
                out.append((overall, mix, self.start(tour, player)))
        p = expected(out[0][1], out[1][1])
        if par.bo5 and best_of == 5:
            p = float(best_of_5(p))
        return out[0], out[1], p

    def observe_match(self, tour, winner, loser, surface, x_w, x_l, retired=False, slam=False):
        """Ein gespieltes Match einschreiben (kein W/O): Neulinge bekommen ihren Start, danach das Elo2-Update."""
        for player, x in ((winner, x_w), (loser, x_l)):
            if self.is_new(tour, player):
                self.starts[(tour, player)] = self.model(tour).predict(x)
                self.pending[(tour, player)] = x
        self.update(tour, winner, loser, surface, retired, slam)
        for player in (winner, loser):
            key = (tour, player)
            if self.n[key] >= self.target and key in self.pending:
                self.model(tour).add(self.pending.pop(key), self.overall[key])


# ------------------------------------------------------------------ Auswertung (nur Daten vor 2020)

def _age(dob, date):
    from .features import age_years
    return age_years(dob, date)


def cold_elo2_probs(df, params=None, target=None, ridge=None, min_samples=None):
    """
    Rohdaten (Schema data/matches.csv, eine Tour oder mehrere) -> je Match (Index wie df): P(Sieger) für Elo2
    (Start 1500) und Elo2 mit Kaltstart, Karriere-Matches beider Spieler vor dem Match (Elo2-Zählung), Level.
    Läuft in echter Reihenfolge, beide Ratings sehen nur frühere Matches.
    """
    from .chronology import chronological, match_dates
    from .data_loader import records
    from .elo import _best_of, _surface

    plain, cold = Elo2(params), ColdElo2(params, target, ridge, min_samples)
    ordered = chronological(df)
    dates = match_dates(ordered)
    tours = ordered['tour'].fillna('atp') if 'tour' in ordered.columns else pd.Series('atp', index=ordered.index)
    cols = ('winner_name', 'loser_name', 'surface', 'best_of', 'status', 'score', 'tourney_level', 'level', 'round',
            'winner_rank', 'loser_rank', 'winner_dob', 'loser_dob')
    out = np.full((len(ordered), 4), np.nan)
    for i, (row, tour, date) in enumerate(zip(records(ordered, cols), tours, dates)):
        w, l, surface, bo = row['winner_name'], row['loser_name'], _surface(row), _best_of(row)
        level = row.get('level') if isinstance(row.get('level'), str) and row.get('level') else 'main'
        x_w = context(level, row.get('round'), row.get('winner_rank'), _age(row.get('winner_dob'), date))
        x_l = context(level, row.get('round'), row.get('loser_rank'), _age(row.get('loser_dob'), date))
        _, _, p_cold = cold.values_for(tour, w, l, surface, bo, x_w, x_l)
        out[i] = (plain.prob(tour, w, l, surface, bo), p_cold, plain.n[(tour, w)], plain.n[(tour, l)])
        if is_walkover(row):
            continue
        plain.observe(row, tour)
        cold.observe_match(tour, w, l, surface, x_w, x_l, is_retired(row), is_slam(row))
    res = pd.DataFrame(out, index=ordered.index, columns=['p_elo2', 'p_cold', 'n_w', 'n_l'])
    res['level'] = ordered['level'].fillna('main').to_numpy() if 'level' in ordered.columns else 'main'
    res['year'] = dates.dt.year.to_numpy()
    res['played'] = [not is_walkover(r) for r in records(ordered, ('status', 'score'))]
    return res.loc[df.index], cold


CAREER_BINS = (0, 5, 20, 50, np.inf)


def log_loss_table(res, eval_from, eval_to):
    """Log Loss Elo2 und Elo2 mit Kaltstart je Level und Karriere-Matches (Minimum beider), Jahre eval_from..eval_to."""
    sel = res[res['played'] & res['year'].between(eval_from, eval_to)].copy()
    for c in ('p_elo2', 'p_cold'):
        sel[f'll_{c[2:]}'] = -np.log(np.clip(sel[c], 1e-15, 1))
    sel['career'] = pd.cut(np.minimum(sel['n_w'], sel['n_l']), CAREER_BINS, right=False,
                           labels=[f'{int(a)}-{b - 1:g}' if b != np.inf else f'{int(a)}+'
                                   for a, b in zip(CAREER_BINS[:-1], CAREER_BINS[1:])])
    rows = []
    for name, part in [('alle', sel)] + [(f'level={k}', g) for k, g in sel.groupby('level')] \
            + [(f'karriere={k}', g) for k, g in sel.groupby('career', observed=True)]:
        rows.append({'schnitt': name, 'n': len(part), 'elo2': part['ll_elo2'].mean(), 'kalt': part['ll_cold'].mean(),
                     'diff': part['ll_cold'].mean() - part['ll_elo2'].mean()})
    return pd.DataFrame(rows)


def weights_frame(cold):
    """Gelernte Abbildung je Tour (Ridge-Gewichte in Elo-Punkten relativ zu 1500) und Zahl der Ziele."""
    return pd.DataFrame({tour: list(m.weights()) + [m.n] for tour, m in cold.models.items()},
                        index=FEATURE_NAMES + ['n_ziele'])


GRID = {'target': (10, 20, 40), 'ridge': (10.0, 50.0, 200.0)}


def main(argv=None):
    import argparse

    from .data_loader import load_matches

    ap = argparse.ArgumentParser(description="Elo2 mit Kaltstart gegen Elo2 (nur Daten vor 2020, #50)")
    ap.add_argument('--tour', default='atp')
    ap.add_argument('--data-start', type=int, default=2015)
    ap.add_argument('--eval-from', type=int, default=2017)
    ap.add_argument('--eval-to', type=int, default=2019)
    ap.add_argument('--grid', action='store_true', help="Ziel-Matches und Ridge über GRID")
    ap.add_argument('--no-refresh', action='store_true')
    args = ap.parse_args(argv)
    if args.eval_to >= 2020:
        raise SystemExit("Kaltstart nur auf Daten vor 2020 wählen (--eval-to <= 2019)")
    df = load_matches(first_year=args.data_start, last_year=args.eval_to, refresh=not args.no_refresh,
                      tour=args.tour)
    fmt = lambda v: f"{v:.4f}"  # noqa: E731
    combos = [(t, r) for t in GRID['target'] for r in GRID['ridge']] if args.grid else [(None, None)]
    for target, ridge in combos:
        res, cold = cold_elo2_probs(df, target=target, ridge=ridge)
        print(f"\nZiel {cold.target} Matches, Ridge {COLD_RIDGE if ridge is None else ridge:g}, "
              f"{args.eval_from}-{args.eval_to}:")
        print(log_loss_table(res, args.eval_from, args.eval_to).to_string(index=False, float_format=fmt))
        if not args.grid:
            print("\nAbbildung Ende", args.eval_to, "(Elo-Punkte gegenüber 1500):")
            print(weights_frame(cold).to_string(float_format=lambda v: f"{v:.1f}"))


if __name__ == "__main__":
    main()
