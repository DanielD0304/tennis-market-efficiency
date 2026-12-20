"""Alle Runden bei höchstens 48 Stunden Pause (#139), optional sechs Jahre vor Holdout (#141)."""
import argparse
from pathlib import Path
import time

import numpy as np
import pandas as pd

from .. import data_loader
from ..elo import is_walkover
from ..sources.match_times import FIRST
from . import metrics, travel
from .experiment import DEV
from .memprofile import peak_text
from .recovery_clock import elapsed, espn_times
from .travel_load import prepared
from .venues_geo import city


def appearances(matches, clocks, archive, *, six_years=False):
    """Pro Tour und Seite das unmittelbar vorige gespielte Match, auch ohne Preis oder Uhrzeit."""
    if not matches.date.is_monotonic_increasing or matches.tour.nunique() != 1:
        raise ValueError('Eine Tour chronologisch erforderlich')
    first_year = DEV[1] - 5 if six_years else DEV[0]
    dates = pd.to_datetime(matches.match_date.astype(str).str[:8], format='%Y%m%d', errors='coerce')
    starts = pd.to_datetime(matches.tourney_date.astype(str).str[:8], format='%Y%m%d', errors='coerce')
    aligned = dates.eq(matches.date) & starts.notna()
    first = dates.eq(starts)
    counts = travel._unique_pairs(matches, aligned & first)
    rows = data_loader.records(matches, travel._FIELDS + ('minutes',))
    last, results = {}, []
    for pos, (row, valid, opening) in enumerate(zip(rows, aligned, first)):
        date = row['date']
        if date.year > DEV[1]:
            break
        if is_walkover(row):
            continue
        names = row['player_a'], row['player_b']
        place = city(row['location'])
        event = str(row['tourney_id']) if pd.notna(row['tourney_id']) else ''
        if valid and opening:
            pair = travel._key(row['match_date'], place, *names)
            valid = pair in archive and counts[row['tour'], pair] == 1
        clock = clocks.get(pos) if valid else None
        fair = row['p_market_fair']
        if (date.year >= first_year and row['level'] == 'main'
                and row['market_source'] in metrics.SHARP_SOURCES and np.isfinite(fair)):
            for side, name in enumerate(names):
                if name not in last:
                    continue
                prev_date, prev_event, prev_place, prev_clock, minutes = last[name]
                days = (date - prev_date).days
                hours = elapsed(prev_clock, clock, minutes, verified=False)
                tournament = bool(event and prev_event and event != prev_event)
                moved = bool(place and prev_place and place != prev_place)
                same = bool(place and prev_place and place == prev_place)
                stayed = same and bool(event and event == prev_event)
                results.append(dict(pos=pos, tour=row['tour'], tourney_name=row['tourney_name'], date=date,
                                    days=days, hours=hours, tournament=tournament, moved=moved, same=same,
                                    stayed=stayed, won=1 - row['label'] if side else row['label'],
                                    expected=1 - fair if side else fair))
        last[names[0]] = last[names[1]] = (date, event, place, clock, row['minutes'])
    return pd.DataFrame(results)


def report(df, n_boot=2000):
    change = df.tournament | df.moved
    short = df.hours.le(48)
    primary = change & short
    both = df.pos.isin(df.loc[primary, 'pos'].value_counts().loc[lambda n: n == 2].index)
    groups = dict(any_change=primary, tournament=short & df.tournament, city=short & df.moved,
                  both_changes=short & df.tournament & df.moved, same_city=short & df.tournament & df.same,
                  one_observed=primary & ~both, longer=change & df.hours.gt(48) & df.hours.le(96),
                  stayed=short & df.stayed)
    counts = dict(changes=int(change.sum()), missing_hours=int((change & df.hours.isna()).sum()))
    rows = []
    for name, mask in groups.items():
        part = df.loc[mask]
        matches = part.pos.nunique()
        b = metrics.paired_bootstrap(part.won, part.expected, groups=metrics.cluster_keys(part),
                                     n_boot=n_boot, seed=0)
        rows.append(dict(group=name, n=len(part), matches=matches, bilateral=len(part) - matches,
                         wins=int(part.won.sum()), expected=part.expected.sum(), blocks=b['n_clusters'],
                         delta=b['mean_diff'], lo=b['ci_low'], hi=b['ci_high']))
    for name in ('longer', 'stayed'):
        delta, lo, hi = travel.contrast(df, primary, groups[name], n_boot)
        rows.append(dict(group='any_change-' + name, delta=delta, lo=lo, hi=hi))
    return pd.DataFrame(rows).assign(**counts)


def historical_report(df, n_boot=2000):
    """Sechs Jahre, feste Hälften und Dev zur Kontrolle gegen #139. Keine Modellwahl."""
    end = DEV[1]
    year = df.date.dt.year
    windows = [(end - 5, end), (end - 5, end - 3), (end - 2, end), DEV]
    frames = [report(df.loc[year.between(a, b)], n_boot).assign(period=f'{a}-{b}') for a, b in windows]
    primary = (df.tournament | df.moved) & df.hours.le(48)
    late = primary & year.between(end - 2, end)
    early = primary & year.between(end - 5, end - 3)
    delta, lo, hi = travel.contrast(df, late, early, n_boot)
    frames.append(pd.DataFrame([dict(period='late-early', group='any_change', delta=delta, lo=lo, hi=hi)]))
    return pd.concat(frames, ignore_index=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--csv', type=Path)
    parser.add_argument('--six-years', action='store_true', help='Sechs Jahre vor Holdout beschreiben')
    args = parser.parse_args(argv)
    if args.csv and args.csv.exists():
        parser.error('Neuen Dateinamen wählen')
    start = time.process_time()
    frames = []
    for tour in ('atp', 'wta'):
        matches = prepared(tour)
        archive = travel.archive_dates(tour, FIRST)
        data = appearances(matches, espn_times(matches, tour), archive, six_years=args.six_years)
        summary = (historical_report(data) if args.six_years else report(data)).assign(tour=tour)
        print(summary.to_string(index=False))
        frames.append(summary)
    if args.csv:
        pd.concat(frames).to_csv(args.csv, index=False, mode='x', float_format='%.6f', lineterminator='\n')
    print(f'{time.process_time() - start:.1f} CPU-Sekunden{peak_text()}')


if __name__ == '__main__':
    main()
