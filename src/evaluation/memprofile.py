"""
Spitzenspeicher und CPU-Zeit des Walk-forward je Schritt (#80): Laden, prepare_matches, Feature-Tabelle, ein gbdt-Fit
und mit --full der ganze Lauf wie im Backtest (market + gbdt, Warm-up 1 Jahr).

    python -m src.evaluation.memprofile --tour atp --start 2025 --end 2026 --refit year
    python -m src.evaluation.memprofile --tour atp --start 2025 --end 2026 --refit year --full --save data/bench/x.parquet

Gemessen wird der private Speicher des Prozesses (Windows: Private Bytes, sonst RSS), alle 20 ms abgetastet; je Schritt
der Höchstwert während des Schritts, am Ende der Prozess-Peak (Windows: peak_pagefile = höchster privater Commit).
CPU-Zeit ist user + system des ganzen Prozesses, also inklusive der LightGBM-Threads. Braucht psutil.

--save schreibt die Vorhersagen des ganzen Laufs, damit sich zwei Code-Stände vergleichen lassen (--compare).
"""
import argparse
import gc
import os
import sys
import threading
import time

import numpy as np
import pandas as pd

MB = 1024 * 1024


def _process():
    try:
        import psutil
    except ImportError as e:  # pragma: no cover - nur ohne psutil
        raise SystemExit("memprofile braucht psutil (pip install psutil)") from e
    return psutil.Process()


def private_bytes(info):
    """Privater Speicher aus psutil.memory_info(): Windows 'private', sonst RSS."""
    return getattr(info, 'private', None) or info.rss


def process_peak(info):
    """Höchster privater Speicher seit Prozessstart, soweit das Betriebssystem ihn kennt (sonst None)."""
    peak = getattr(info, 'peak_pagefile', None)
    if peak:
        return peak
    try:
        import resource
        kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return kb * (1 if sys.platform == 'darwin' else 1024)
    except (ImportError, AttributeError):
        return None


def peak_text():
    """', Spitzenspeicher 2.3 GB' für Laufzeit-Zeilen (Prozess-Peak bis jetzt); leer ohne psutil."""
    try:
        import psutil
    except ImportError:
        return ''
    peak = process_peak(psutil.Process().memory_info())
    return f", Spitzenspeicher {peak / 1024 ** 3:.1f} GB" if peak else ''


class Meter:
    """Misst Schritte: with meter.step('Laden'): ... -> meter.rows mit CPU-Sekunden, Uhrzeit und Speicher."""

    def __init__(self, interval=0.02, log=print):
        self.proc = _process()
        self.interval, self.log = interval, log
        self.rows = []

    def _sample(self, stop, box):
        while not stop.wait(self.interval):
            box[0] = max(box[0], private_bytes(self.proc.memory_info()))

    def step(self, name):
        meter = self

        class _Step:
            def __enter__(self):
                gc.collect()
                self.before = private_bytes(meter.proc.memory_info())
                self.box = [self.before]
                self.stop = threading.Event()
                self.thread = threading.Thread(target=meter._sample, args=(self.stop, self.box), daemon=True)
                cpu = meter.proc.cpu_times()
                self.cpu, self.wall = cpu.user + cpu.system, time.perf_counter()
                self.thread.start()
                return self

            def __exit__(self, *_):
                cpu = meter.proc.cpu_times()
                wall = time.perf_counter() - self.wall
                self.stop.set()
                self.thread.join()
                gc.collect()
                after = private_bytes(meter.proc.memory_info())
                row = {'schritt': name, 'cpu_s': cpu.user + cpu.system - self.cpu, 'uhr_s': wall,
                       'vorher_mb': self.before / MB, 'peak_mb': max(self.box[0], after) / MB, 'nachher_mb': after / MB}
                meter.rows.append(row)
                meter.log(f"  {name}: CPU {row['cpu_s']:.1f} s, Uhr {wall:.1f} s, Speicher {row['vorher_mb']:.0f} -> "
                          f"Peak {row['peak_mb']:.0f} -> {row['nachher_mb']:.0f} MB")
                return False

        return _Step()

    def table(self):
        out = pd.DataFrame(self.rows)
        info = self.proc.memory_info()
        cpu = self.proc.cpu_times()
        # Linux zählt den Speicher je CPU-Kern vor und meldet den Prozess-Peak deshalb ungenau, mit 16-KB-Seiten (Raspberry
        # Pi 5) um einige MB. Der Peak des Prozesses ist nie kleiner als der höchste abgetastete Wert.
        peak = max((process_peak(info) or 0) / MB, out['peak_mb'].max())
        total = {'schritt': 'Prozess gesamt', 'cpu_s': cpu.user + cpu.system, 'uhr_s': out['uhr_s'].sum(),
                 'vorher_mb': np.nan, 'peak_mb': peak,
                 'nachher_mb': private_bytes(info) / MB}
        return pd.concat([out, pd.DataFrame([total])], ignore_index=True)


def profile(tour, start, end, refit='year', warmup=1, data_start=None, full=False, refresh=False, log=print):
    """Schritte messen -> (Tabelle, Vorhersagen des ganzen Laufs oder None)."""
    from ..config import default_config
    from ..data_loader import load_matches
    from ..models.gbdt import GBDTPredictor
    from .backtest import walk_forward
    from .predictors import MODEL_COLUMNS, make_predictors, prepare_matches

    meter = Meter(log=log)
    data_start = data_start or default_config.data_years_start
    with meter.step('Laden'):
        df = load_matches(first_year=min(data_start, start), last_year=end, refresh=refresh, tour=tour)
    log(f"  {len(df)} Zeilen, {df.shape[1]} Spalten")
    with meter.step('prepare_matches'):
        matches = prepare_matches(df, columns=MODEL_COLUMNS)
        del df
    log(f"  {len(matches)} Matches, {matches.shape[1]} Spalten, "
        f"{matches.memory_usage(deep=True).sum() / MB:.0f} MB im Frame")
    predictors = make_predictors(['market', 'gbdt'], gbdt_refit=refit, tour=tour)
    gbdt = next(p for p in predictors if isinstance(p, GBDTPredictor))
    with meter.step('Feature-Tabelle'):
        gbdt.prepare(matches)
    log(f"  Feature-Tabelle {gbdt.table.shape}, {gbdt.table.memory_usage(deep=True).sum() / MB:.0f} MB")
    first = pd.Timestamp(f"{start - warmup}-01-01")
    with meter.step('ein gbdt-Fit'):
        # Derselbe Fit wie im ersten Fenster des Walk-forward; der ganze Lauf nutzt ihn danach weiter
        history = matches[matches['date'] < first]
        window = matches[(matches['date'] >= first) & (matches['date'] < first + pd.DateOffset(months=1))]
        gbdt.fit(history)
        gbdt.predict(window)
        del history, window
    predictions = None
    if full:
        with meter.step('Walk-forward (Rest)'):
            predictions = walk_forward(matches, predictors, start, end, freq='month', log=lambda *a: None,
                                       warmup=warmup)
    return meter.table(), predictions


def compare(path_a, path_b, models=('gbdt',)):
    """Größte Abweichung der Vorhersagen zweier --save-Dateien je Modell (gleiche match_id)."""
    a = pd.read_parquet(path_a).set_index('match_id')
    b = pd.read_parquet(path_b).set_index('match_id')
    common = a.index.intersection(b.index)
    out = {'n_a': len(a), 'n_b': len(b), 'n_gemeinsam': len(common)}
    for m in models:
        pa, pb = a.loc[common, f'p_{m}'].to_numpy(float), b.loc[common, f'p_{m}'].to_numpy(float)
        both = np.isfinite(pa) & np.isfinite(pb)
        out[f'{m}_max_abs'] = float(np.max(np.abs(pa[both] - pb[both]))) if both.any() else np.nan
        out[f'{m}_nan_gleich'] = bool((np.isfinite(pa) == np.isfinite(pb)).all())
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="Spitzenspeicher und CPU-Zeit des Walk-forward je Schritt (#80)")
    ap.add_argument('--tour', default='atp')
    ap.add_argument('--start', type=int, default=2025)
    ap.add_argument('--end', type=int, default=2026)
    ap.add_argument('--refit', default='year')
    ap.add_argument('--warmup', type=int, default=1)
    ap.add_argument('--data-start', type=int, default=None)
    ap.add_argument('--full', action='store_true', help="auch den ganzen Walk-forward messen")
    ap.add_argument('--refresh', action='store_true', help="data/matches.csv vorher aktualisieren")
    ap.add_argument('--save', default=None, help="Vorhersagen des ganzen Laufs als Parquet speichern")
    ap.add_argument('--out', default=None, help="Messtabelle als CSV speichern")
    ap.add_argument('--dtype', default=None, choices=('float32', 'float64'),
                    help="Feature-Matrix für gbdt (Standard: models.gbdt.DTYPE)")
    ap.add_argument('--compare', nargs=2, metavar=('A', 'B'), help="zwei --save-Dateien vergleichen und beenden")
    args = ap.parse_args(argv)
    if args.compare:
        print(compare(*args.compare))
        return
    if args.dtype:
        from ..models import gbdt
        gbdt.DTYPE = np.dtype(args.dtype).type
    table, predictions = profile(args.tour, args.start, args.end, args.refit, args.warmup, args.data_start,
                                 args.full or bool(args.save), args.refresh)
    print(table.to_string(index=False, float_format=lambda v: f"{v:.1f}"))
    for path, write in ((args.out, lambda p: table.to_csv(p, index=False)),
                        (args.save, lambda p: predictions.to_parquet(p, index=False))):
        if path and (path != args.save or predictions is not None):
            os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
            if os.path.exists(path):
                raise SystemExit(f"{path} existiert schon, nicht überschrieben")
            write(path)
            print(f"Gespeichert: {path}")


if __name__ == "__main__":
    main()
