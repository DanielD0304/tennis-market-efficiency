"""Reise, geschätzte Erholung, Vorbelastung und individuelle Reaktion (#137).

    python -m src.evaluation.travel_load
    python -m src.evaluation.travel_load --verified lokale_zeiten.csv

Dev-Diagnose auf dem scharfen Markt. Kein Live-Modell.
"""
import argparse
from collections import defaultdict, deque
from dataclasses import dataclass
import math
from pathlib import Path
import time

import numpy as np
import pandas as pd

from .. import data_loader
from ..elo import is_walkover
from ..sources.match_times import FIRST
from . import experiment, metrics, travel
from .experiment import DEV
from .memprofile import peak_text
from .predictors import PREPARE_COLUMNS, fit_logistic, logit, prepare_matches, sigmoid
from .recovery_clock import Clock, elapsed, espn_times, verified_times
from .venues_geo import coordinates, distance

STATS = tuple(side + '_' + k for side in ('w', 'l') for k in ('svpt', 'ace', 'df'))
MASKS = {'atp': 'itf,challenger=0.37,main=0.14', 'wta': 'itf,main=0.42'}
FIELDS = ('player_a', 'player_b', 'date', 'minutes', 'masked', 'level', 'market_source',
          'p_market_fair', 'label', 'score', 'status') + STATS
FEATURES = ('hours', 'points', 'intensity', 'tolerance', 'support', 'masked')
REGRESSORS = ('constant', 'travel', 'pressure', 'intensity', 'burden', 'personal')
MODELS = {'additive': 4, 'joint': 5, 'full': 6}


def contested(row):
    """Gespielte Punkte abzüglich Asse und Doppelfehler. Keine Rekonstruktion aus Games."""
    total = 0
    for side in ('w_', 'l_'):
        n, ace, df = (row[side + key] for key in ('svpt', 'ace', 'df'))
        if not (math.isfinite(n) and n > 0 and ace >= 0 and df >= 0 and ace + df <= n):
            return math.nan
        total += n - ace - df
    return total


def tolerance(history):
    """Ridge-Steigung für hohe Last mit freiem Achsenabschnitt, auf die Person zentriert."""
    n = len(history)
    heavy = [error for flag, error in history if flag]
    k = len(heavy)
    if k == 0 or k == n:
        return 0., False
    centered = sum(heavy) - k * sum(error for _, error in history) / n
    return centered / (12 + k * (1 - k / n)), True


@dataclass(frozen=True)
class Previous:
    date: pd.Timestamp
    clock: Clock | None
    minutes: float
    points: float
    masked: bool


def features(matches, trips, clocks, *, verified=False):
    """Je Tour chronologisch. Fehlende Messung des letzten Spiels sperrt ältere Ersatzwerte."""
    if not matches.date.is_monotonic_increasing or matches.tour.nunique() > 1:
        raise ValueError('Eine Tour in zeitlicher Reihenfolge erforderlich')
    target = dict(zip(trips.pos, trips.player))
    history = defaultdict(lambda: deque(maxlen=80))
    last, pending, result = {}, [], {}
    day = None
    for pos, row in enumerate(data_loader.records(matches, FIELDS)):
        date = row['date']
        if date.year > DEV[1]:
            break
        if is_walkover(row):
            continue
        if date != day:
            for name, flag, error in pending:
                history[name].append((flag, error))
            pending.clear()
            day = date
        names = row['player_a'], row['player_b']
        clock = clocks.get(pos)
        if (row['level'] == 'main' and row['market_source'] in metrics.SHARP_SOURCES
                and math.isfinite(row['p_market_fair'])):
            for side, name in enumerate(names):
                old = last.get(name)
                if old is None or not 1 <= (day - old.date).days <= 7:
                    continue
                hours = elapsed(old.clock, clock, old.minutes, verified=verified)
                intensity = (math.sqrt(old.minutes / 120 * old.points / 150)
                             if math.isfinite(old.minutes) and old.minutes > 0 else math.nan)
                if target.get(pos) == name:
                    result[pos] = (hours, old.points, intensity, *tolerance(history[name]), old.masked)
                if math.isfinite(hours) and math.isfinite(intensity):
                    error = (row['label'] - row['p_market_fair']) * (1 if side == 0 else -1)
                    pending.append((name, hours <= 48 and old.points >= 160, error))
        # Die Statistik dieser Partie wird erst für die nächste Partie zugänglich.
        last[names[0]] = last[names[1]] = Previous(day, clock, row['minutes'], contested(row), row['masked'])
    if result.keys() != target.keys():
        raise ValueError('Zuordnung der Rückkehrer zur letzten Partie stimmt nicht')
    values = pd.DataFrame([result[pos] for pos in trips.pos], index=trips.index, columns=FEATURES)
    return trips.join(values)


def design(frame, coords):
    km = [distance(coords.get(a), coords.get(b)) for a, b in zip(frame.origin, frame.destination)]
    out = frame.assign(km=km, constant=1.)
    out['travel'] = np.log1p(out.km / 1000)
    out['pressure'] = 2 ** (-out.hours / 36)
    out['burden'] = out.travel * out.pressure * out.intensity
    out['personal'] = out.burden * out.tolerance / 0.05
    return out


def predict(frame):
    """Alle früheren Ortswechsel einschließlich Vorrunden, derselbe Test je Quartal und Modell."""
    if frame.tour.nunique() > 1:
        raise ValueError('Fits nach Tour trennen')
    data = frame.dropna(subset=list(REGRESSORS)).copy()
    data = data.loc[data.date.dt.year.between(FIRST, DEV[1])].copy()
    data['market'] = data.expected
    for name in MODELS:
        data[name] = np.nan
    quarters = data.date.dt.to_period('Q')
    for period in sorted(quarters[quarters.dt.year >= DEV[0]].unique()):
        train = data.loc[data.date < period.start_time]
        test = data.loc[quarters == period]
        assert train.empty or train.date.max() < test.date.min()
        for name, size in MODELS.items():
            cols = list(REGRESSORS[:size])
            weights = fit_logistic(train[cols], train.won, l2=12, offset=logit(train.expected))
            data.loc[test.index, name] = sigmoid(logit(test.expected) + test[cols].to_numpy() @ weights)
    out = data.loc[data.date.dt.year >= DEV[0]]
    assert np.isfinite(out[list(MODELS)].to_numpy()).all()
    return out


def _comparison(group, metric, frame, left, right, n_boot):
    b = metrics.paired_bootstrap(left, right, n_boot=n_boot, seed=0, groups=metrics.cluster_keys(frame))
    return dict(group=group, metric=metric, n=b['n'], blocks=b['n_clusters'],
                full_or_won=np.mean(left) if len(left) else np.nan,
                reference=np.mean(right) if len(right) else np.nan,
                delta=b['mean_diff'], lo=b['ci_low'], hi=b['ci_high'])


def report(frame, n_boot=2000):
    forecast = predict(frame)
    rows = []
    for group, days in [('short', 3), ('week', 7)]:
        def subset(df):
            return df.loc[df.date.dt.year.between(*DEV) & df.stage.ne('earlier') & df.days.le(days)]

        eligible, part = subset(frame), subset(forecast)
        coverage = dict(eligible=len(eligible), timed=int(eligible.hours.notna().sum()),
                        with_intensity=int((eligible.hours.notna() & eligible.intensity.notna()).sum()),
                        complete=len(part), after_mask=int(part.masked.eq(False).sum()),
                        personal_support=int(part.support.sum()))
        loss = metrics.pointwise_log_loss(part.won, part.full)
        for ref in ('market', 'additive', 'joint'):
            other = metrics.pointwise_log_loss(part.won, part[ref])
            rows.append({**coverage, **_comparison(group, 'full-' + ref, part, loss, other, n_boot)})
        rare = part.loc[part.hours.le(48) & part.km.ge(1000) & part.points.ge(160)]
        rows.append({**coverage, **_comparison(group, 'rare_won-market', rare, rare.won, rare.expected, n_boot)})
    return pd.DataFrame(rows)


def prepared(tour):
    # load_matches setzt fehlende Aufschlagzahlen auf null. Hier müssen sie als fehlend erkennbar bleiben.
    path = Path(data_loader.MATCHES_PATH)
    columns = set(PREPARE_COLUMNS + STATS + ('minutes', 'location', 'tourney_ioc'))
    before = path.stat()
    raw = pd.read_csv(path, low_memory=False, usecols=columns.__contains__,
                      dtype={'match_date': str, 'tourney_date': str})
    print('Datenstand', data_loader.source_stamp(path, len(raw), before))
    year = pd.to_numeric(raw.tourney_date.str[:4], errors='coerce')
    raw = raw.loc[raw.tour.eq(tour) & year.between(FIRST, DEV[1])].copy()
    for col in STATS + ('minutes',):
        raw[col] = pd.to_numeric(raw[col], errors='coerce')
    raw['masked'] = experiment._mask_hits(raw, experiment.parse_mask(MASKS[tour]), DEV[0])
    matches = prepare_matches(raw, with_elo=False)
    return matches.loc[matches.date.dt.year.between(FIRST, DEV[1])].reset_index(drop=True)


def load(tour, verified=None):
    matches = prepared(tour)
    dates = travel.archive_dates(tour, FIRST)
    trips = travel.returns(matches, {tour: dates}, first_year=FIRST, with_keys=True)
    trips = trips.loc[trips.move.eq('different')]
    clocks = verified_times(matches, tour, verified) if verified else espn_times(matches, tour)
    return features(matches, trips, clocks, verified=bool(verified))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verified', type=Path, help='Nur bestätigte UTC-Zeiten (tour,match_id,start_utc,end_utc)')
    parser.add_argument('--csv', type=Path, help='Neue Datei mit Aggregaten, ohne Einzelmatches')
    args = parser.parse_args(argv)
    if args.csv and args.csv.exists():
        parser.error(f'{args.csv} existiert bereits')
    start = time.process_time()
    frames = {tour: load(tour, args.verified) for tour in ('atp', 'wta')}
    coords = coordinates({venue for frame in frames.values() for venue in (*frame.origin, *frame.destination)})
    source = 'verified' if args.verified else 'estimated'
    results = pd.concat([report(design(frame, coords)).assign(tour=tour, clock=source)
                         for tour, frame in frames.items()], ignore_index=True)
    print(results.to_string(index=False))
    if args.csv:
        results.to_csv(args.csv, index=False, mode='x', float_format='%.6f', lineterminator='\n')
    print(f'{time.process_time() - start:.1f} CPU-Sekunden{peak_text()}')


if __name__ == '__main__':
    main()
