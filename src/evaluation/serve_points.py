"""Quartalsweise Diagnose für Aufschlagpunkte, ausschließlich Dev (#147).

python -m src.evaluation.serve_points --tour atp
"""
import argparse
from collections import defaultdict, deque
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.special import logit

from .. import data_loader, player_style
from ..models.serve_interaction import Match, ServeInteraction
from . import experiment, metrics, travel
from .experiment import DEV
from .memprofile import peak_text
from .predictors import PREPARE_COLUMNS, prepare_matches
from .travel_load import MASKS
from .venues_geo import city

FIRST = 2015
EMBARGO = 21
STATS = tuple(f'{s}_{k}' for s in ('w', 'l') for k in ('svpt', '1stIn', '1stWon', '2ndWon', 'ace', 'df'))


def observations(matches, archive):
    """Zeitnachweis wie #135. Unmaskierte Statistik dient als Ziel, nicht als aktuelles Merkmal."""
    dates = pd.to_datetime(matches.match_date.astype(str).str[:8], format='%Y%m%d', errors='coerce')
    starts = pd.to_datetime(matches.tourney_date.astype(str).str[:8], format='%Y%m%d', errors='coerce')
    valid = dates.eq(matches.date) & starts.notna()
    opening = dates.eq(starts)
    pairs = travel._unique_pairs(matches, valid & opening)
    cols = ('tour', 'tourney_name', 'date', 'match_date', 'player_a', 'player_b', 'surface', 'status',
            'location', 'label', 'masked') + STATS
    out = []
    for row, ok, first in zip(data_loader.records(matches, cols), valid, opening):
        if not ok or row['status'] != 'completed' or not pd.notna(row['surface']):
            continue
        a, b = row['player_a'], row['player_b']
        if a == b or not str(row['surface']).strip():
            continue
        if first:
            key = travel._key(row['match_date'], city(row['location']), a, b)
            if not key or key not in archive or pairs[row['tour'], key] != 1:
                continue
        w, l = (player_style.service(row, side) for side in ('w', 'l'))
        if not w or not l or not all(v.is_integer() for v in (*w, *l)):
            continue
        x, y = (w, l) if row['label'] == 1 else (l, w)
        match = Match(row['date'].toordinal(), a, b, row['surface'], int(x.first_won + x.second_won),
                      int(x.points), int(y.first_won + y.second_won), int(y.points))
        out.append(dict(match=match, date=row['date'], tour=row['tour'], tourney_name=row['tourney_name'],
                        player_a=a, player_b=b, masked=row['masked']))
    return pd.DataFrame(out)


def load(tour):
    # Fehlende Einzelstatistiken dürfen nicht als 0 gelten.
    path = Path(data_loader.MATCHES_PATH)
    before = path.stat()
    keep = set(PREPARE_COLUMNS + STATS + ('location',))
    raw = pd.read_csv(path, low_memory=False, usecols=keep.__contains__,
                      dtype={'tourney_date': str, 'match_date': str})
    print(data_loader.source_stamp(path, len(raw), before))
    year = pd.to_numeric(raw.tourney_date.str[:4], errors='coerce')
    raw = raw.loc[year.between(FIRST, DEV[1]) & raw.tour.eq(tour) & raw.level.eq('main')].copy()
    raw['masked'] = experiment._mask_hits(raw, experiment.parse_mask(MASKS[tour]), DEV[0])
    matches = prepare_matches(raw, with_elo=False)
    matches = matches.loc[matches.date.dt.year.between(FIRST, DEV[1])].reset_index(drop=True)
    total = int((matches.date.dt.year.ge(DEV[0]) & matches.status.eq('completed')).sum())
    return observations(matches, travel.archive_dates(tour, FIRST)), total


def profiles(train):
    """Aufschlag und zugelassene Punkte der letzten 30 Spiele, mindestens fünf wie #127."""
    histories = defaultdict(lambda: deque(maxlen=player_style.WINDOW))
    wins = total = 0
    for m in train:
        histories[m.a].append((m.won_a, m.total_a, m.won_b, m.total_b))
        histories[m.b].append((m.won_b, m.total_b, m.won_a, m.total_a))
        wins += m.won_a + m.won_b
        total += m.total_a + m.total_b

    def odds(w, n):
        return logit(np.clip(w / n, 1e-6, 1 - 1e-6))

    mean = odds(wins, total)
    values = {}
    for name, rows in histories.items():
        if len(rows) >= player_style.MIN_MATCHES:
            w, n, v, t = np.sum(rows, axis=0)
            values[name] = odds(w, n), odds(v, t)
    return mean, values


def losses(train, test, cutoff):
    """Zwei Aufschlagrichtungen als eine Verlustsumme pro Match für den Block-Bootstrap."""
    assert train and max(m.day for m in train) < cutoff
    base, full = (ServeInteraction(dim=d, seed=0) for d in (0, 4))
    for model in (base, full):
        model.fit(train, cutoff, precondition=True)
        if not model.converged or model.n_observations != 2 * len(train):
            raise RuntimeError(f'Fit prüfen: {model.dim}, Stichtag {cutoff}, {model.counts}')
    known = set(base.players)
    seen = {frozenset((m.a, m.b)) for m in train}
    mean, simple = profiles(train)
    for m in test:
        args = m.a, m.b, m.surface, m.day
        z0, z4 = logit(base.predict(*args)), logit(full.predict(*args))
        without = z4 - [full.interaction(m.a, m.b), full.interaction(m.b, m.a)]
        sa, ra = simple.get(m.a, (mean, mean))
        sb, rb = simple.get(m.b, (mean, mean))
        profile = np.array([sa + rb, sb + ra]) - mean
        z = np.stack((z0, z4, without, profile))
        nll = np.logaddexp(0., z) * [m.total_a, m.total_b] - z * [m.won_a, m.won_b]
        pair = frozenset((m.a, m.b))
        yield dict(new=pair <= known and pair not in seen, points=m.total_a + m.total_b,
                   **dict(zip(('strength', 'full', 'without', 'profile'), nll.sum(axis=1))))


def walk(data):
    if data.tour.nunique() != 1 or not data.date.is_monotonic_increasing:
        raise ValueError('Eine Tour in zeitlicher Reihenfolge erforderlich')
    quarters = data.date.dt.to_period('Q')
    for period in sorted(quarters[quarters.dt.year.between(*DEV)].unique()):
        cutoff = period.start_time - pd.Timedelta(days=EMBARGO)
        train = data.loc[(data.date < cutoff) & ~data.masked, 'match'].tolist()
        test = data.loc[quarters == period].copy()
        print(period, len(train), 'Training,', len(test), 'Prüfung', flush=True)
        assert test.date.min() >= period.start_time
        scores = pd.DataFrame(losses(train, test.match, cutoff.toordinal()), index=test.index)
        yield test.drop(columns=['match', 'masked']).join(scores).assign(quarter=str(period))


def report(df, n_boot=2000):
    """Blockweise Verlustsumme und Punktzahl gemeinsam ziehen, auch bei ungleichen Matchlängen."""
    for group, part in [('all', df), ('new', df.loc[df.new])]:
        if part.empty:
            continue
        for kind in ('tourney_week', 'player_week'):
            codes = metrics.cluster_keys(part, kind)
            blocks = int(codes.max()) + 1
            counts = np.bincount(codes, weights=part.points)
            rng = np.random.default_rng(0)
            weights = rng.multinomial(blocks, np.full(blocks, 1 / blocks), size=n_boot)
            sizes = weights @ counts
            for ref in ('strength', 'without', 'profile'):
                diff = part.full - part[ref]
                totals = np.bincount(codes, weights=diff)
                samples = weights @ totals / sizes
                lo, hi = np.percentile(samples, [2.5, 97.5]) if blocks > 1 else (np.nan, np.nan)
                by_quarter = diff.groupby(part.quarter).sum()
                yield dict(group=group, cluster=kind, reference=ref, matches=len(part), blocks=blocks,
                           points=int(counts.sum()), quarters=len(by_quarter), better=int((by_quarter < 0).sum()),
                           full=part.full.sum() / counts.sum(), baseline=part[ref].sum() / counts.sum(),
                           delta=diff.sum() / counts.sum(), lo=lo, hi=hi)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tour', choices=['atp', 'wta'], required=True)
    parser.add_argument('--csv', type=Path)
    args = parser.parse_args(argv)
    if args.csv and args.csv.exists():
        parser.error('Neuen Dateinamen wählen')
    start = time.process_time()
    data, total = load(args.tour)
    scores = pd.concat(walk(data), ignore_index=True)
    if scores.quarter.nunique() != 16 or not np.isfinite(scores[['full', 'strength', 'without', 'profile']]).all().all():
        raise ValueError('Prüfquartale oder Vorhersagen fehlen')
    table = pd.DataFrame(report(scores)).assign(tour=args.tour, completed=total)
    print(table.to_string(index=False))
    if args.csv:
        table.to_csv(args.csv, index=False, mode='x', float_format='%.8f', lineterminator='\n')
    print(f'{time.process_time() - start:.1f} CPU-Sekunden{peak_text()}')


if __name__ == '__main__':
    main()
