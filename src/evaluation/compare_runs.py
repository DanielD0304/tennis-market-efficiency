"""
Vorhersagen aus verschiedenen Läufen auf denselben Matches vergleichen (#42), etwa dasselbe Modell mit und ohne
Score-Maske. Innerhalb eines Laufs vergleicht das der Experiment-Runner selbst.

    python -m src.evaluation.experiment --tour atp --variants gbdt:gaps=typical --issue 42 --no-log --save data/eval/voll
    python -m src.evaluation.experiment --tour atp --variants gbdt:gaps=typical --issue 42 --no-log --save data/eval/luecke --mask-scores itf,challenger=quali
    python -m src.evaluation.compare_runs voll=data/eval/voll/atp.parquet:gbdt luecke=data/eval/luecke/atp.parquet:gbdt

Jede Angabe heißt <name>=<datei>:<modell>, die erste ist die Basis. Tabelle und Konfidenzintervalle kommen aus
metrics.compare_to_base (gepaarter Block-Bootstrap auf den gemeinsamen Matches). --years teilt zusätzlich nach Jahren.
"""
import argparse

import pandas as pd

from . import metrics
from .backtest import _fmt


def parse_run(text):
    """'voll=ordner/atp.parquet:gbdt:gaps=nan' -> ('voll', 'ordner/atp.parquet', 'gbdt:gaps=nan')."""
    name, sep, rest = text.partition('=')
    path, dot, model = rest.partition('.parquet:')
    if not (sep and name and dot and model):
        raise ValueError(f"{text!r} hat nicht die Form name=datei.parquet:modell")
    if name == 'market':
        raise ValueError("'market' ist der Marktpreis, der Lauf braucht einen anderen Namen")
    return name, path + '.parquet', model


def join_runs(runs):
    """
    runs: [(Name, Vorhersagen, Modell)] -> ein Frame mit p_<Name> je Lauf und den übrigen Spalten des ersten. Alle Läufe
    müssen dieselben Matches in derselben A/B-Sicht enthalten, sonst ValueError.
    """
    name, first, model = runs[0]
    out = first[[c for c in first.columns if not c.startswith('p_') or c == 'p_market']].copy()
    for name, frame, model in runs:
        if len(frame) != len(out) or not (frame['match_id'].to_numpy() == out['match_id'].to_numpy()).all() \
                or not (frame['label'].to_numpy() == out['label'].to_numpy()).all():
            raise ValueError(f"{name}: andere Matches als {runs[0][0]}")
        out[f'p_{name}'] = frame[f'p_{model}'].to_numpy()
    return out


def compare(runs, years=False, n_boot=2000, seed=0):
    """compare_to_base gegen den ersten Lauf, mit years je Jahr noch einmal (Spalte jahr, 'alle' = ganzes Fenster)."""
    joined = join_runs(runs)
    names = [name for name, _, _ in runs]
    parts = [('alle', joined)] + ([(str(y), g.reset_index(drop=True)) for y, g in joined.groupby('year')] if years else [])
    tables = []
    for year, frame in parts:
        t = metrics.compare_to_base(frame, names, base=names[0], n_boot=n_boot, seed=seed)
        t.insert(0, 'jahr', year)
        tables.append(t)
    return pd.concat(tables, ignore_index=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Vorhersagen aus verschiedenen Läufen vergleichen")
    ap.add_argument('runs', nargs='+', metavar='NAME=DATEI:MODELL', help="der erste Lauf ist die Basis")
    ap.add_argument('--years', action='store_true', help="zusätzlich je Jahr")
    ap.add_argument('--bootstrap', type=int, default=2000)
    ap.add_argument('--csv', default=None, help="Tabelle zusätzlich als CSV schreiben")
    args = ap.parse_args(argv)
    try:
        parsed = [parse_run(r) for r in args.runs]
        if len(parsed) < 2 or len({name for name, _, _ in parsed}) < len(parsed):
            raise ValueError("mindestens zwei Läufe mit verschiedenen Namen")
        table = compare([(name, pd.read_parquet(path), model) for name, path, model in parsed], args.years, args.bootstrap)
    except ValueError as e:
        ap.error(str(e))
    print(_fmt(table))
    if args.csv:
        table.to_csv(args.csv, index=False, encoding='utf-8', lineterminator='\n')


if __name__ == "__main__":
    main()
