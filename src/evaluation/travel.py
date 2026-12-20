"""Ortswechsel nach Halbfinale und Finale (#135). Reine Diagnose, nur Dev.

python -m src.evaluation.travel
"""
import argparse
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
import hashlib
from pathlib import Path
import time

import numpy as np
import pandas as pd

from .. import data_loader
from ..elo import is_walkover
from ..names import player_key
from ..sources import tuk
from . import metrics
from .experiment import DEV
from .memprofile import peak_text
from .predictors import MODEL_COLUMNS, prepare_matches
from .venues_geo import city, coordinates, distance


@lru_cache(maxsize=30000)
def _name(name):
    return player_key(name)


def _key(date, location, a, b):
    """Paar am Spielort, unabhängig von Sieger und Spielstand."""
    x, y = _name(a), _name(b)
    if not location or not x or not y or x == y or not (x[1] and y[1]):
        return None
    return str(date)[:8], location, *sorted([x, y])


def confirmed_dates(rows):
    """Nur eindeutige Paarungen einer Tour aus dem lokalen tennis-data-Archiv."""
    counts = Counter(_key(r['match_date'], city(r['location']), r['winner_name'], r['loser_name'])
                     for r in rows)
    return {k for k, n in counts.items() if k and n == 1}


def _unique_pairs(matches, candidate):
    """Ein Datum aus dem Archiv muss auf beiden Seiten eindeutig zuzuordnen sein."""
    cols = ('tour', 'match_date', 'location', 'player_a', 'player_b')
    return Counter((tour, _key(day, city(place), a, b)) for tour, day, place, a, b
                   in matches.loc[candidate, list(cols)].itertuples(index=False, name=None))


@dataclass(frozen=True)
class _Last:
    date: pd.Timestamp
    event: str
    place: str
    country: str
    timing: str
    result: str


def _result(rnd, won):
    if rnd == 'F':
        return 'champion' if won else 'runner_up'
    if not won and rnd == 'SF':
        return 'semi'
    if not won and rnd in ('QF', 'R16', 'R32', 'R64', 'R128'):
        return 'earlier'
    return ''


def _exposure(last, date, event, visited):
    if not last or not last.timing or not last.event or date <= last.date:
        return None
    if visited or last.event == event or (date - last.date).days > 7:
        return ''
    return last.result


def _returner(exposures):
    """Genau eine späte Runde. Vergleich früherer Niederlagen nur ohne späte Runde."""
    if None in exposures:
        return None
    deep = [i for i, stage in enumerate(exposures) if stage in ('semi', 'runner_up', 'champion')]
    if deep:
        return deep[0] if len(deep) == 1 else None
    return exposures.index('earlier') if exposures.count('earlier') == 1 else None


_FIELDS = ('tour', 'tourney_id', 'tourney_name', 'date', 'match_date', 'tourney_date', 'location',
           'tourney_ioc', 'level', 'round', 'player_a', 'player_b', 'label', 'score', 'status',
           'p_market_fair', 'market_source')
_OUTPUT = ('tour', 'tourney_name', 'date', 'stage', 'days', 'strict', 'origin', 'destination',
           'move', 'country_change', 'won', 'expected')


def returns(matches, verified, *, first_year=DEV[0], with_keys=False):
    """Die letzte tatsächlich gespielte Partie aller Level bis unmittelbar vor dem aktuellen Match.

    verified enthält für jede Tour die Menge der bestätigten Paarungen vom Turnierstart.
    Beide Zeitregeln benutzen dieselbe Historie, unbekannte Termine werden nie übersprungen.
    Für #137 optional auch Vorlauf, Zeilenposition und Name der zurückkehrenden Person.
    """
    if not matches['date'].is_monotonic_increasing:
        raise ValueError('Matches chronologisch anordnen')
    dates = pd.to_datetime(matches['match_date'].astype(str).str[:8], format='%Y%m%d', errors='coerce')
    starts = pd.to_datetime(matches['tourney_date'].astype(str).str[:8], format='%Y%m%d', errors='coerce')
    aligned = dates.eq(matches['date']) & starts.notna()
    pairs = _unique_pairs(matches, aligned & dates.eq(starts))
    last, seen, out = {}, set(), []
    rows = zip(data_loader.records(matches, _FIELDS), aligned, dates.eq(starts))
    for pos, (row, valid, first_day) in enumerate(rows):
        date, tour = row['date'], row['tour']
        if date.year > DEV[1]:
            break
        if is_walkover(row):
            continue
        event = str(row['tourney_id']) if pd.notna(row['tourney_id']) else ''
        country = str(row['tourney_ioc']) if pd.notna(row['tourney_ioc']) else ''
        place = city(row['location'])
        names = row['player_a'], row['player_b']
        players = [(tour, name) for name in names]
        timing = ''
        if valid and not first_day:
            timing = 'strict'
        elif valid:
            pair = _key(row['match_date'], place, *names)
            if pair and pairs[tour, pair] == 1 and pair in verified.get(tour, ()):
                timing = 'archive'
        if (date.year >= first_year and row['level'] == 'main' and event and timing
                and row['market_source'] in metrics.SHARP_SOURCES and np.isfinite(row['p_market_fair'])):
            prev = [last.get(p) for p in players]
            exposures = [_exposure(old, date, event, (p, event) in seen) for old, p in zip(prev, players)]
            i = _returner(exposures)
            if i is not None:
                old = prev[i]
                strict = timing == 'strict' and all(m.timing == 'strict' for m in prev)
                move = ('same' if old.place == place else 'different') if old.place and place else 'unknown'
                border = ('same' if old.country == country else 'different') if old.country and country else 'unknown'
                # Die Auswahl steht vor dem Lesen von Ergebnis und Preisrichtung fest.
                keys = (pos, names[i]) if with_keys else ()
                out.append((tour, row['tourney_name'], date, old.result, (date - old.date).days, strict,
                            (old.country, old.place), (country, place), move, border,
                            row['label'] if i == 0 else 1 - row['label'],
                            row['p_market_fair'] if i == 0 else 1 - row['p_market_fair']) + keys)
        for i, p in enumerate(players):
            seen.add((p, event))
            last[p] = _Last(date, event, place, country, timing, _result(str(row['round']), row['label'] == 1 - i))
    return pd.DataFrame(out, columns=_OUTPUT + (('pos', 'player') if with_keys else ()))


def groups(df, coords):
    """Festgelegte Teilmengen je Tour (#135), geografische Teilmengen nur für SF- und Finalverlierer."""
    km = pd.Series([distance(coords.get(a), coords.get(b)) for a, b in zip(df.origin, df.destination)],
                   index=df.index, dtype=float)
    short = df.days.le(3)
    away = df.move.eq('different')
    lost = df.stage.isin(['semi', 'runner_up'])
    primary = lost & short & away
    cuts = {'loss_short': primary, 'loss_4_7': lost & ~short & away,
            'loss_same_city': lost & short & df.move.eq('same'),
            'loss_unknown_city': lost & short & df.move.eq('unknown'),
            'loss_domestic': primary & df.country_change.eq('same'),
            'loss_abroad': primary & df.country_change.eq('different'),
            'loss_under_1000': primary & km.lt(1000), 'loss_from_1000': primary & km.ge(1000),
            'loss_unknown_km': primary & km.isna()}
    for stage in ('semi', 'runner_up', 'champion', 'earlier'):
        cuts[stage + '_short'] = df.stage.eq(stage) & short & away
        if stage != 'earlier':
            cuts[stage + '_4_7'] = df.stage.eq(stage) & ~short & away
    return cuts


def contrast(df, left, right, n_boot=2000):
    """Differenz zweier Mittelwerte. Für beide Seiten dieselben Turnierwochen ziehen."""
    joined = df.loc[left | right]
    codes = metrics.cluster_keys(joined)
    blocks = len(np.unique(codes))
    if not left.any() or not right.any():
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(0)
    weights = rng.multinomial(blocks, np.full(blocks, 1 / blocks), size=n_boot)
    diffs = (joined.won - joined.expected).to_numpy()
    samples, means, counts = [], [], []
    for mask in (left, right):
        take = mask.loc[joined.index].to_numpy(bool)
        means.append(diffs[take].mean())
        totals = weights @ np.bincount(codes[take], weights=diffs[take], minlength=blocks)
        sizes = weights @ np.bincount(codes[take], minlength=blocks)
        counts.append(len(np.unique(codes[take])))
        samples.append(np.divide(totals, sizes, out=np.full(n_boot, np.nan), where=sizes > 0))
    delta = means[0] - means[1]
    if min(counts) < 2:
        return delta, np.nan, np.nan
    return delta, *np.nanpercentile(samples[0] - samples[1], [2.5, 97.5])


def report(df, coords, n_boot=2000):
    cuts = groups(df, coords)
    rows = []
    for name, mask in cuts.items():
        part = df.loc[mask]
        b = metrics.paired_bootstrap(part.won, part.expected, groups=metrics.cluster_keys(part), n_boot=n_boot, seed=0)
        rows.append(dict(group=name, n=len(part), wins=int(part.won.sum()), expected=part.expected.sum(),
                         blocks=b['n_clusters'], delta=b['mean_diff'], lo=b['ci_low'], hi=b['ci_high']))
    comparisons = []
    for a, b in [('loss_short', 'loss_4_7'), ('loss_abroad', 'loss_domestic'),
                 ('loss_from_1000', 'loss_under_1000'), ('loss_short', 'champion_short')]:
        delta, lo, hi = contrast(df, cuts[a], cuts[b], n_boot)
        comparisons.append(dict(left=a, right=b, delta=delta, lo=lo, hi=hi))
    return pd.DataFrame(rows), pd.DataFrame(comparisons)


def archive_dates(tour, first_year):
    years = range(first_year, DEV[1] + 1)
    if tuk.missing(years, tour):
        raise FileNotFoundError(f'tennis-data {tour} fehlt für {tuk.missing(years, tour)}')
    digest = hashlib.sha256()
    for year in years:
        digest.update(Path(tuk.path(year, tour)).read_bytes())
    print(f'tennis-data {tour} {years.start}–{years.stop - 1} sha256={digest.hexdigest()[:12]}')
    return confirmed_dates(tuk.load(years, tour))


def load(tour):
    verified = archive_dates(tour, DEV[0] - 1)
    raw = data_loader.load_matches(first_year=2015, last_year=DEV[1], tour=tour, refresh=False)
    print('Datenstand', raw.attrs['daten'])
    matches = prepare_matches(raw, with_elo=False, columns=MODEL_COLUMNS + ('location',))
    return returns(matches, {tour: verified})


def summaries(frames, coords):
    """Nur aggregierte Werte. Bei Vergleichen ist delta die linke minus die rechte Gruppe."""
    for tour, df in frames.items():
        for rule, part in [('archive', df), ('strict', df.loc[df.strict])]:
            groups_table, comparisons = report(part, coords)
            yield groups_table.assign(tour=tour, dates=rule, comparison='')
            yield comparisons.rename(columns={'left': 'group', 'right': 'comparison'}).assign(tour=tour, dates=rule)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--csv', type=Path, help='Neue Datei mit Gruppen und Vergleichen, ohne Einzelmatches')
    args = ap.parse_args(argv)
    if args.csv and args.csv.exists():
        ap.error(f'{args.csv} existiert bereits')
    start = time.process_time()
    frames = {tour: load(tour) for tour in ('atp', 'wta')}
    coords = coordinates({venue for frame in frames.values() for venue in (*frame.origin, *frame.destination)})
    summary = pd.concat(summaries(frames, coords), ignore_index=True)
    summary = summary[['tour', 'dates', 'group', 'comparison', 'n', 'wins', 'expected', 'blocks', 'delta', 'lo', 'hi']]
    for column in ('n', 'wins', 'blocks'):
        summary[column] = summary[column].astype('Int64')
    print(summary.to_string(index=False))
    if args.csv:
        summary.to_csv(args.csv, index=False, mode='x', float_format='%.6f', lineterminator='\n')
    print(f'{time.process_time() - start:.1f} CPU-Sekunden{peak_text()}')


if __name__ == '__main__':
    main()
