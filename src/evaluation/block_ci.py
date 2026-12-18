"""
Naives KI gegen Block-KI (#85) auf gespeicherten Walk-forward-Vorhersagen, ohne neuen Backtest.

    python -m src.evaluation.block_ci data/bench/out/baseline_atp.parquet data/bench/out/baseline_wta.parquet

Je Datei: significance_vs_market auf der Haupttour mit scharfem Preis, naiv (cluster=None), Turnier × Woche
und Spieler-Woche, dazu Faktor = Breite Block-KI / Breite naives KI. --by-year: gbdt je Jahr.
Quelle der Tabelle „Block-KI (#85)" in docs/BASELINE.md.
"""
import argparse

import pandas as pd

from . import metrics
from .backtest import filter_levels

CLUSTERS = (None, 'tourney_week', 'player_week')


def block_table(pred, models, n_boot=2000, seed=0):
    out = {cl: metrics.significance_vs_market(pred, models, n_boot=n_boot, seed=seed, cluster=cl).set_index('model')
           for cl in CLUSTERS}
    naive = out[None]
    rows = []
    for m in naive.index:
        row = {'model': m, 'n': naive.loc[m, 'n'], 'diff': naive.loc[m, 'mean_diff']}
        width = naive.loc[m, 'ci_high'] - naive.loc[m, 'ci_low']
        for cl, s in out.items():
            k = cl or 'naiv'
            row[f'{k}_ci'] = f"[{s.loc[m, 'ci_low']:+.4f}, {s.loc[m, 'ci_high']:+.4f}]"
            row[f'{k}_G'] = s.loc[m, 'n_clusters']
            if cl:
                row[f'{k}_faktor'] = (s.loc[m, 'ci_high'] - s.loc[m, 'ci_low']) / width
        row['go'] = metrics.go_no_go(out['tourney_week'].reset_index(), m)
        rows.append(row)
    return pd.DataFrame(rows)


def by_year(pred, models, model='gbdt', n_boot=2000, seed=0):
    rows = []
    for year, g in pred.groupby('year'):
        a = metrics.significance_vs_market(g, models, n_boot=n_boot, seed=seed, cluster=None).set_index('model').loc[model]
        b = metrics.significance_vs_market(g, models, n_boot=n_boot, seed=seed).set_index('model').loc[model]
        rows.append({'year': year, 'n': a['n'], 'G': b['n_clusters'], 'diff': a['mean_diff'],
                     'naiv': f"[{a['ci_low']:+.4f}, {a['ci_high']:+.4f}]",
                     'tourney_week': f"[{b['ci_low']:+.4f}, {b['ci_high']:+.4f}]",
                     'faktor': (b['ci_high'] - b['ci_low']) / (a['ci_high'] - a['ci_low'])})
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    ap.add_argument('files', nargs='+', help='Parquet mit Walk-forward-Vorhersagen (p_<modell>, label, ...)')
    ap.add_argument('--n-boot', type=int, default=2000)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--by-year', action='store_true')
    args = ap.parse_args(argv)
    fmt = lambda v: f"{v:.4f}"  # noqa: E731
    for path in args.files:
        pred = filter_levels(pd.read_parquet(path), ['main'])
        models = ['market'] + [c[2:] for c in pred.columns if c.startswith('p_') and c != 'p_market']
        print(f"\n=== {path} ===")
        print(block_table(pred, models, args.n_boot, args.seed).to_string(index=False, float_format=fmt))
        if args.by_year and 'gbdt' in models and 'year' in pred:
            print(by_year(pred, models, n_boot=args.n_boot, seed=args.seed).to_string(index=False, float_format=fmt))


if __name__ == '__main__':
    main()
