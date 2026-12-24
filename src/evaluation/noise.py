"""
Rauschgrenze (#84): Wie stark schwankt der Log Loss des Standardmodells allein durch den Seed?

    python -m src.evaluation.noise --tour atp --seeds 10       # fehlende Seeds rechnen, dann die Tabelle
    python -m src.evaluation.noise --tour all --report         # nur die Tabelle aus den gespeicherten Vorhersagen

Je Seed ein Walk-forward mit demselben gbdt auf denselben Matches (Standard 2025–2026, jährlicher Refit). Alle Seeds
teilen eine Feature-Tabelle und laufen nacheinander, damit immer nur ein Modell im Speicher liegt. Nach jedem Seed
wird gespeichert: Ein abgebrochener Lauf macht beim nächsten fehlenden Seed weiter, wenn Daten, Code und Fenster gleich sind.
Quelle der Tabelle „Rauschgrenze" in docs/BASELINE.md.
"""
import argparse
import itertools
import os
import time

import numpy as np
import pandas as pd
from scipy.stats import chi2

from .. import cache
from ..models.gbdt import SharedTable, make_gbdt
from ..sources.common import DATA_DIR
from . import metrics
from .backtest import TOURS, walk_forward
from .experiment import TABLE_CODE, require_confirm
from .memprofile import peak_text
from .predictors import make_predictors, tour_of

CODE = [*TABLE_CODE, 'models/gbdt.py', 'models/calibration.py']
KEEP = ['match_id', 'date', 'tour', 'level', 'status', 'market_source', 'label', 'p_market']


def default_path(tour):
    return os.path.join(DATA_DIR, 'eval', f'noise_{tour}.parquet')


def load(tour, data_start, end):
    """(Matches, Quelle der Feature-Tabelle) wie im Backtest: Standardmodell mit der Vorgeschichte der Tour (#123)."""
    from ..history import Recipe, load_recipes, model_recipes
    from .backtest import load_prepared
    recipes = model_recipes(['gbdt'], tour, data_start)
    if not recipes:
        return load_prepared(tour, data_start, end), None
    sources = load_recipes(tour, recipes.values(), data_start, end, refresh=False)
    return sources[Recipe()], sources[recipes['gbdt']]


def seed_runs(matches, seeds, start, end, refit='year', source=None, log=print):
    """Liefert nacheinander (Seed, Vorhersagen aus walk_forward). source: Matches mit Vorgeschichte für die Tabelle."""
    tour = tour_of(matches)
    shared = SharedTable(source=source, log=log)
    del source
    for seed in seeds:
        model = make_gbdt(f'gbdt:seed={seed}', refit=refit, shared=shared, tour=tour)
        shared.get(matches)
        shared.source = None  # die Tabelle steht, die Vorgeschichte wird nicht mehr gebraucht
        yield seed, walk_forward(matches, [*make_predictors(['market']), model], start, end, log=log)


def run(tour, n_seeds, start=2025, end=2026, refit='year', data_start=2015, path=None, log=print):
    """Rechnet die fehlenden Seeds 0 bis n_seeds - 1 und speichert nach jedem -> Vorhersagen mit p_seed<k>."""
    path = path or default_path(tour)
    out = pd.read_parquet(path) if os.path.exists(path) else None
    todo = [k for k in range(n_seeds) if out is None or f'p_seed{k}' not in out]
    if not todo:
        return out
    matches, source = load(tour, data_start, end)
    stamp = {'daten': matches.attrs.get('daten', ''), 'code': cache.code_hash(CODE), 'fenster': f'{start}–{end}',
             'refit': refit, 'data_start': data_start}
    if out is not None and out.attrs != stamp:
        raise SystemExit(f"{path} stammt von einem anderen Stand. Anderen Pfad mit --out wählen.\n"
                         f"  Datei: {out.attrs}\n  jetzt: {stamp}")
    t0, c0 = time.time(), time.process_time()
    runs = seed_runs(matches, todo, start, end, refit, source, log)
    del source
    for seed, pred in runs:
        col = pred.pop(f'p_gbdt:seed={seed}')
        if out is None:
            out = pred[[c for c in KEEP if c in pred]].copy()
        elif not out['match_id'].equals(pred['match_id']):
            raise RuntimeError("Die Seeds sehen verschiedene Matches")
        out[f'p_seed{seed}'] = col.to_numpy()
        out.attrs = stamp
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        out.to_parquet(path + '.tmp', index=False)
        os.replace(path + '.tmp', path)
        log(f"{tour} Seed {seed} fertig: {(time.process_time() - c0) / 60:.1f} CPU-Minuten, "
            f"{(time.time() - t0) / 60:.1f} min seit Beginn{peak_text()}")
    return out


def spread(values):
    """
    Streuung der Log Losses über Seeds: sd mit 95-%-KI (Chi-Quadrat, Normalverteilung angenommen), Spannweite und
    95-%-Quantil der Beträge aller paarweisen Differenzen. diff95 = 1,96 · √2 · sd ist dasselbe Quantil aus sd.
    """
    v = np.asarray(values, float)
    k = len(v) - 1
    sd = v.std(ddof=1)
    pairs = [abs(a - b) for a, b in itertools.combinations(v, 2)]
    return {'seeds': len(v), 'll': v.mean(), 'sd': sd, 'sd_low': sd * np.sqrt(k / chi2.ppf(0.975, k)),
            'sd_high': sd * np.sqrt(k / chi2.ppf(0.025, k)), 'spannweite': v.max() - v.min(),
            'paare95': np.quantile(pairs, 0.95), 'diff95': 1.96 * np.sqrt(2) * sd}


def noise_table(pred):
    """Streuung je Auswahl: Haupttour (Punkt 4 der Annahmeregel), Haupttour mit scharfem Preis, alle Level."""
    cols = [c for c in pred if c.startswith('p_seed')]
    played = pred[(pred['status'] != 'W/O') & pred[cols].notna().all(axis=1)]
    main = played[played['level'] == 'main']
    sharp = main[main['market_source'].isin(metrics.SHARP_SOURCES) & main['p_market'].notna()]
    rows = []
    for name, g in (('Haupttour', main), ('Haupttour scharf', sharp), ('alle Level', played)):
        if len(g):
            rows.append({'auswahl': name, 'n': len(g), **spread([metrics.log_loss(g['label'], g[c]) for c in cols])})
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    ap.add_argument('--tour', default='all', help="atp | wta | all")
    ap.add_argument('--seeds', type=int, default=10)
    ap.add_argument('--start', type=int, default=2025)
    ap.add_argument('--end', type=int, default=2026)
    ap.add_argument('--gbdt-refit', default='year')
    ap.add_argument('--out', default=None, help="Parquet der Vorhersagen (nur mit einer Tour)")
    ap.add_argument('--report', action='store_true', help="nichts rechnen, nur auswerten")
    ap.add_argument('--confirm', action='store_true', help="Holdout wirklich auswerten (Abnahme eines Milestones, #86)")
    args = ap.parse_args(argv)
    require_confirm(ap, args)
    if args.seeds < 3:
        ap.error("--seeds braucht mindestens 3")
    if args.out and args.tour == 'all':
        ap.error("--out nur zusammen mit --tour atp oder --tour wta")
    for tour in TOURS if args.tour == 'all' else [args.tour]:
        path = args.out or default_path(tour)
        pred = pd.read_parquet(path) if args.report else run(tour, args.seeds, args.start, args.end, args.gbdt_refit,
                                                             path=path)
        print(f"\n=== {tour.upper()} {pred.attrs['fenster']}, Refit {pred.attrs['refit']}, {pred.attrs['daten']} ===")
        print(noise_table(pred).to_string(index=False, float_format=lambda v: f"{v:.6f}"))


if __name__ == '__main__':
    main()
