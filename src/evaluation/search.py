"""
Verschachtelte Hyperparameter-Suche für LightGBM (#52, docs/EXPERIMENTS.md): wählen auf 2021–2022 (experiment.SELECT),
bestätigen auf 2023–2024 (experiment.VERIFY). Den Holdout sieht die Suche nie.

    python -m src.evaluation.search --list                         # die 40 Konfigurationen als Variantennamen
    python -m src.evaluation.search --tour atp --part 1/4          # Wahl: Walk-forward 2021–2022, jährlicher Refit
    python -m src.evaluation.search --rank                         # Top 5 je Tour mit KI und Quartalen

Die Wahl schreibt nicht ins Experiment-Log, sondern je Tour und Konfiguration eine Zeile in data/eval/search_52.csv
(--part teilt die 40 Konfigurationen in Teile, die nacheinander laufen können; jeder Teil rechnet die Basis neu).
--rank druckt die Top 5 und den Befehl für die Bestätigung, die dann regulär mit dem Experiment-Runner läuft und ins
Log geht:

    python -m src.evaluation.experiment --window verify --tour atp --variants <top 5> --issue 52

Reihenfolge nach #52: erst suchen, wenn die Feature-Issues (#47, #48) entschieden sind, weil sich das Optimum mit den
Features verschiebt. Deshalb verlangt die Wahl --prefix mit dem dann angenommenen Modell; ohne --prefix bricht sie ab,
bevor Daten geladen werden. --list und --rank gehen ohne. Seit #47 ist 'gbdt' das Standardmodell der Tour (ATP und WTA
serve + elox, feature_groups.DEFAULT_GROUPS): --prefix gbdt sucht auf dem Standardmodell, gbdt.<gruppe> nimmt eine
weitere Gruppe dazu (z.B. eine aus #48), gbdt.plain rechnet ohne Gruppen wie vor #47. Bis #48 entschieden ist, laufen nur
die Einzelexperimente aus Punkt 3 und 4 (tuning.LEVEL_VARIANTS, MONOTONE_VARIANTS) mit dem Runner auf dem Dev-Fenster.
Die Basis im Vergleich ist 'gbdt', also das Standardmodell; die Varianten erben dessen Gruppen.
"""
import argparse
import os
import time

import pandas as pd

from . import metrics
from .backtest import TOURS, load_prepared
from .experiment import NOISE_LL, SELECT, VERIFY, run_tour_prepared, table_cache_key
from .memprofile import peak_text

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT_PATH = os.path.join(REPO_ROOT, 'data', 'eval', 'search_52.csv')
TOP = 5
DEFAULT_PREFIX = 'gbdt'
PREFIX_REQUIRED = ("Die Suche (#52) läuft erst nach den Feature-Issues #47 und #48, weil sich das Optimum mit den "
                   "Features verschiebt. --prefix mit dem dann angenommenen Modell angeben (gbdt = Standardmodell "
                   "serve + elox nach #47, gbdt.<gruppe> mit einer weiteren angenommenen Gruppe aus #48). Bis dahin nur tuning.LEVEL_VARIANTS und "
                   "MONOTONE_VARIANTS mit dem Experiment-Runner messen.")
RESULT_COLUMNS = ['tour', 'variante', 'fenster', 'refit', 'n_main', 'dll_alle', 'dll_main', 'dll_main_scharf',
                  'ki_low', 'ki_high', 'quartale', 'dll_challenger', 'dll_itf']


def parse_part(text):
    """'2/4' -> (2, 4); leer -> (1, 1)."""
    if not text:
        return 1, 1
    k, _, n = str(text).partition('/')
    k, n = int(k), int(n)
    if not 1 <= k <= n:
        raise ValueError(f"--part {text}: erwartet k/n mit 1 <= k <= n")
    return k, n


def part_of(variants, part):
    """Teil k von n (fast gleich groß, Reihenfolge bleibt)."""
    k, n = part
    size, extra = divmod(len(variants), n)
    start = (k - 1) * size + min(k - 1, extra)
    return variants[start:start + size + (1 if k <= extra else 0)]


def result_rows(table, variants, tour, window, refit):
    """Je Variante eine Zeile mit den Kennzahlen aus metrics.compare_to_base."""
    rows = []
    for v in variants:
        t = table[table['model'] == v].set_index('scope')
        get = (lambda scope, col: t.loc[scope, col] if scope in t.index else float('nan'))
        rows.append({'tour': tour, 'variante': v, 'fenster': f"{window[0]}–{window[1]}", 'refit': refit,
                     'n_main': get('main', 'n'), 'dll_alle': get('alle', 'mean_diff'),
                     'dll_main': get('main', 'mean_diff'), 'dll_main_scharf': get('main, scharfer Preis', 'mean_diff'),
                     'ki_low': get('main', 'ci_low'), 'ki_high': get('main', 'ci_high'),
                     'quartale': get('main', 'quarters_better'), 'dll_challenger': get('challenger', 'mean_diff'),
                     'dll_itf': get('itf', 'mean_diff')})
    return rows


def append_results(rows, path=OUT_PATH):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    frame = pd.DataFrame(rows, columns=RESULT_COLUMNS)
    new = not os.path.exists(path) or os.path.getsize(path) == 0
    frame.to_csv(path, mode='a', header=new, index=False, encoding='utf-8')


def rank(results, top=TOP, noise=NOISE_LL):
    """
    Top-Konfigurationen je Tour nach dem Log Loss der Haupttour (Differenz zur Basis, aufsteigend). Je Tour und Variante
    zählt die letzte Zeile (ein wiederholter Teil überschreibt). Spalte ueber_rauschen: Verbesserung mindestens die
    Rauschgrenze aus #36 und KI ohne 0. -> DataFrame mit Rang je Tour.
    """
    r = results.drop_duplicates(['tour', 'variante', 'fenster', 'refit'], keep='last')
    r = r.sort_values(['tour', 'dll_main']).groupby('tour', sort=True).head(top).copy()
    r['rang'] = r.groupby('tour').cumcount() + 1
    r['ueber_rauschen'] = (r['dll_main'] <= -noise) & (r['ki_high'] < 0)
    return r


def spread(top):
    """Streuung der Top-Konfigurationen je Tour: Spannweite und Standardabweichung von dll_main."""
    g = top.groupby('tour')['dll_main']
    return pd.DataFrame({'bester': g.min(), 'spannweite': g.max() - g.min(), 'std': g.std(ddof=1)})


def confirm_command(top, tour):
    names = ','.join(top.loc[top['tour'] == tour, 'variante'])
    return f"python -m src.evaluation.experiment --window verify --tour {tour} --variants {names} --issue 52"


def parse_args(argv=None):
    from ..config import default_config
    from ..models.tuning import MAX_CONFIGS, SEARCH_SEED

    ap = argparse.ArgumentParser(description="Hyperparameter-Suche für gbdt (#52): wählen auf "
                                             f"{SELECT[0]}–{SELECT[1]}, bestätigen auf {VERIFY[0]}–{VERIFY[1]}")
    ap.add_argument('--list', action='store_true', help="Nur die Variantennamen drucken")
    ap.add_argument('--rank', action='store_true', help="Top 5 je Tour aus den Ergebnissen drucken")
    ap.add_argument('--tour', default='all', help="atp | wta | all")
    ap.add_argument('--n', type=int, default=MAX_CONFIGS, help=f"Konfigurationen (höchstens {MAX_CONFIGS})")
    ap.add_argument('--seed', type=int, default=SEARCH_SEED, help="Seed der Stichprobe (fest, damit Teile passen)")
    ap.add_argument('--prefix', default=None,
                    help="Modell, auf dem gesucht wird, z.B. gbdt (Standardmodell) oder gbdt.<gruppe>; Pflicht für die Wahl (erst nach #47/#48), "
                         f"für --list und --rank Standard {DEFAULT_PREFIX}")
    ap.add_argument('--part', default='', metavar='K/N', help="Nur Teil K von N der Konfigurationen rechnen")
    ap.add_argument('--gbdt-refit', default='year', help="year (Standard der Suche nach #52) | quarter")
    ap.add_argument('--data-start', type=int, default=default_config.data_years_start)
    ap.add_argument('--bootstrap', type=int, default=1000)
    ap.add_argument('--no-cache', action='store_true')
    ap.add_argument('--out', default=OUT_PATH)
    args = ap.parse_args(argv)
    if args.prefix is None:
        if not (args.list or args.rank):
            ap.error(PREFIX_REQUIRED)
        args.prefix = DEFAULT_PREFIX
    try:
        args.part_k_n = parse_part(args.part)
        from ..models.tuning import search_variants
        args.variant_list = search_variants(args.n, args.seed, args.prefix)
    except ValueError as e:
        ap.error(str(e))
    return args


def main(argv=None):
    args = parse_args(argv)
    if args.list:
        print(','.join(args.variant_list))
        return
    if args.rank:
        top = rank(pd.read_csv(args.out))
        print(top.to_string(index=False, float_format=lambda v: f"{v:+.4f}"))
        print("\nStreuung der Top 5 (dll_main):")
        print(spread(top).to_string(float_format=lambda v: f"{v:.4f}"))
        for tour in sorted(top['tour'].unique()):
            print(f"\nBestätigen ({tour.upper()}):\n  {confirm_command(top, tour)}")
        return

    variants = part_of(args.variant_list, args.part_k_n)
    window = SELECT  # fest: die Suche wählt nur auf 2021–2022
    tours = list(TOURS) if args.tour == 'all' else [args.tour]
    print(f"Suche #52: {len(variants)} von {len(args.variant_list)} Konfigurationen (Teil {args.part or '1/1'}), "
          f"Fenster {window[0]}–{window[1]}, Refit {args.gbdt_refit}")
    for tour in tours:
        t0, c0 = time.time(), time.process_time()
        key = None if args.no_cache else table_cache_key(tour, args.data_start, window[1], {})
        matches = load_prepared(tour, args.data_start, window[1])
        _, table, _ = run_tour_prepared(matches, variants, window, refit=args.gbdt_refit, cache_key=key,
                                        n_boot=args.bootstrap, cluster=metrics.DEFAULT_CLUSTER)
        del matches
        append_results(result_rows(table, variants, tour, window, args.gbdt_refit), args.out)
        print(f"\n{tour.upper()}: {len(variants)} Konfigurationen in {args.out}; {(time.process_time() - c0) / 60:.1f} "
              f"CPU-Minuten, {(time.time() - t0) / 60:.1f} Minuten Uhrzeit{peak_text()}")


if __name__ == "__main__":
    main()
