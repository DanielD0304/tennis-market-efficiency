"""Diagnose zu #133 im Dev-Fenster. Keine Entscheidung über einen Modelleinsatz.

python -m src.evaluation.fatigue                 # Nur Markt, schnell
python -m src.evaluation.fatigue --fit          # Basis und Varianten von #127, einmalig
python -m src.evaluation.fatigue --read         # Lokale Vorhersagen des Fits auswerten
"""
import argparse
from pathlib import Path
import time

import numpy as np
import pandas as pd

from .. import data_loader, history
from ..sources.common import DATA_DIR
from . import experiment, metrics
from .fatigue_cases import CASES, cases
from .memprofile import peak_text
from .predictors import MODEL_COLUMNS, prepare_matches


BASE = 'gbdt:history=2005'
VARIANTS = {'recovery': 'gbdt.recovery:history=2005', 'condition': 'gbdt.condition:history=2005'}
MASKS = {'atp': ('itf,challenger=0.37', 'itf,challenger=0.37,main=0.14'),
         'wta': ('itf,main=0.42', 'itf,main=0.42')}
KEYS = ['match_id', 'tour', 'tourney_name', 'date', 'player_a', 'player_b', 'label', 'status', 'market_source']


def _mask(df, tour):
    scores, stats = MASKS[tour]
    return experiment.apply_masks(df, experiment.parse_mask(scores), experiment.parse_mask(stats), experiment.DEV[0])


def prepare(tour, fit):
    """Einteilung vor der Auswertung, aus identischen Rohzeilen ab 2015 wie bei #127."""
    end = experiment.DEV[1]
    if fit:
        from ..feature_groups import normalize_groups
        normalize_groups(VARIANTS)  # Modellpfad braucht die beiden optionalen Gruppen aus #129
        sources = history.load_recipes(tour, [history.Recipe(history=2005)], 2015, end,
                                       transform=lambda d: _mask(d, tour))
        return sources[history.Recipe()], sources
    raw = data_loader.load_matches(first_year=2015, last_year=end, tour=tour, refresh=False)
    print('Datenstand', raw.attrs['daten'])
    return prepare_matches(_mask(raw, tour), with_elo=False, columns=MODEL_COLUMNS), None


def sample(matches, flags, predictions=None):
    """Gleiche Reihenfolge wie walk_forward, damit selbst doppelte Match-IDs keine Zeilen vervielfachen."""
    dev = matches.loc[matches['date'].dt.year.between(*experiment.DEV)]
    frame = dev.loc[flags.index, KEYS].join(flags)
    frame['p_market'] = dev.loc[flags.index, 'p_market_fair']
    if predictions is not None:
        pd.testing.assert_frame_equal(dev[KEYS].reset_index(drop=True), predictions[KEYS].reset_index(drop=True))
        pos = dev.index.get_indexer(flags.index)
        paired = predictions.iloc[pos]
        np.testing.assert_allclose(frame['p_market'], paired['p_market'], equal_nan=True)
        for name in (BASE, *VARIANTS.values()):
            frame['p_' + name] = paired['p_' + name].to_numpy()
    return frame.reset_index(drop=True)


def _mean_interval(df, differences, n_boot):
    b = metrics.paired_bootstrap(differences, np.zeros(len(df)), groups=metrics.cluster_keys(df),
                                 n_boot=n_boot, seed=0)
    return dict(blocks=b['n_clusters'], mean=b['mean_diff'], lo=b['ci_low'], hi=b['ci_high'])


def _direction(df, case):
    return np.where(df[case].eq('a'), 1, -1)


def market_report(frame, n_boot=2000):
    """Prognosefehler aus Sicht der belasteten Seite in Anteilen. Negativ heißt weniger Siege als erwartet."""
    sharp = metrics.common_sample(frame, ['market'])
    rows = []
    for case in CASES:
        group = sharp[case]
        selected = sharp[group.isin(['a', 'b'])]
        sign = _direction(selected, case)
        delta = (selected['label'] - selected['p_market']).to_numpy() * sign
        rows.append(dict(case=case, total=len(sharp), unknown=int((group == 'unknown').sum()),
                         both=int((group == 'both').sum()), neither=int((group == 'neither').sum()),
                         n=len(selected), wins=int((sign * (2 * selected['label'] - 1) > 0).sum()),
                         **_mean_interval(selected, delta, n_boot)))
    return pd.DataFrame(rows)


def model_report(frame, n_boot=2000):
    """Mit und ohne Belastung auf je denselben Matches, getrennt vom Marktvergleich."""
    rows = []
    for scope, sources in [('main', None), ('sharp', metrics.SHARP_SOURCES)]:
        models = [BASE, *VARIANTS.values()] + (['market'] if sources else [])
        common = metrics.common_sample(frame, models, sources=sources)
        for case, model in VARIANTS.items():
            group = common[case]
            for tag, mask in [('all', group.notna()), ('one', group.isin(['a', 'b'])), ('neither', group == 'neither')]:
                part = common[mask]
                label, base = part['label'], part['p_' + BASE]
                loss = metrics.pointwise_log_loss(label, part['p_' + model])
                diff = loss - metrics.pointwise_log_loss(label, base)
                stats = _mean_interval(part, diff, n_boot)
                if tag == 'one':
                    err = (label - base).to_numpy() * _direction(part, case)
                    stats.update({'base_' + k: v for k, v in _mean_interval(part, err, n_boot).items()
                                  if k != 'blocks'})
                if sources and len(part):
                    stats['gap'] = loss.mean() - metrics.log_loss(label, part['p_market'])
                rows.append(dict(scope=scope, case=case, group=tag, n=len(part), **stats))
    return pd.DataFrame(rows)


def measure(tour, mode, path):
    if mode == 'read':
        return pd.read_parquet(path)
    if mode == 'fit' and path.exists():
        raise FileExistsError(f'{path} existiert bereits, mit --read auswerten')
    matches, sources = prepare(tour, mode == 'fit')
    flags = cases(matches)
    if mode == 'market':
        return sample(matches, flags)
    predictions, _, predictors = experiment.run_tour_prepared(
        matches, list(VARIANTS.values()), experiment.DEV, refit='quarter', sources=sources, base=BASE)
    del predictors, sources
    report_frame = sample(matches, flags, predictions)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as stream:
        report_frame.to_parquet(stream, index=False)
    print(f'Lokale Vorhersagen für #133 in {path}')
    return report_frame


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--tour', choices=['atp', 'wta', 'all'], default='all')
    modes = ap.add_mutually_exclusive_group()
    modes.add_argument('--fit', dest='mode', action='store_const', const='fit')
    modes.add_argument('--read', dest='mode', action='store_const', const='read')
    ap.set_defaults(mode='market')
    args = ap.parse_args(argv)
    for tour in MASKS if args.tour == 'all' else [args.tour]:
        start = time.process_time()
        print(f'{tour.upper()} Dev {experiment.DEV} – {args.mode}')
        frame = measure(tour, args.mode, Path(DATA_DIR) / 'eval' / f'fatigue-133-{tour}.parquet')
        print(market_report(frame).to_string(index=False))
        if args.mode != 'market':
            print(model_report(frame).to_string(index=False))
        print(f'{time.process_time() - start:.1f} CPU-Sekunden{peak_text()}')


if __name__ == '__main__':
    main()
