"""
Hyperparameter-Suche für LightGBM (#52): Suchraum, Stichprobe der Konfigurationen als Variantennamen, Zeilengewichte
nach Level und Monotonie-Constraints. Das Standardmodell 'gbdt' und der Live-Pfad nutzen nichts davon; alles ist nur
über Varianten 'gbdt:<key>=<wert>' erreichbar (models/gbdt.py, PREDICTOR_KEYS). Seit #47 sitzen diese Varianten auf dem
Standardmodell der Tour (Gruppen serve + elox); 'gbdt.plain:<key>=<wert>' rechnet ohne Gruppen wie vor #47.

    gbdt:num_leaves=31:min_data_in_leaf=500:lambda_l1=1   # Einstellungen (Felder von GBDTParams oder LightGBM direkt)
    gbdt:main_weight=2                                    # Haupttour-Zeilen doppelt gewichtet, Rest 1
    gbdt:monotone=1                                       # p(A) steigt in elo2_mix_diff und elo_diff
    gbdt:monotone=elo2_mix_diff+elo2_diff                 # eigene Spalten, mit '+' getrennt

Die Suche selbst läuft mit python -m src.evaluation.search (wählen auf 2021–2022, bestätigen auf 2023–2024).
"""
import numpy as np
import pandas as pd

# Monotonie (#52): A gewinnt eher, je größer der Rating-Vorsprung. Die Spiegelung im Training (swap: _diff -> -_diff,
# Label umgedreht) ist damit verträglich.
MONOTONE_DEFAULT = ('elo2_mix_diff', 'elo_diff')

# Suchraum aus #52. Der Standard (GBDTParams) liegt jeweils im Raster.
SPACE = {
    'num_leaves': [7, 15, 31, 63],
    'min_data_in_leaf': [50, 100, 200, 500, 1000],
    'feature_fraction': [0.5, 0.65, 0.8, 1.0],
    'lambda_l1': [0, 0.1, 1, 5],
    'lambda_l2': [0, 1, 5, 20],
    'path_smooth': [0, 1, 10, 50],
    'learning_rate': [0.02, 0.03, 0.05],
    'val_months': [6, 12, 18],
}
# Werte des Standardmodells im Suchraum (lambda_l1 und path_smooth sind bei LightGBM 0)
DEFAULT = {'num_leaves': 15, 'min_data_in_leaf': 200, 'feature_fraction': 0.8, 'lambda_l1': 0, 'lambda_l2': 1.0,
           'path_smooth': 0, 'learning_rate': 0.03, 'val_months': 12}
MAX_CONFIGS = 40
SEARCH_SEED = 52


def monotone_vector(features, spec):
    """
    LightGBM-Vektor monotone_constraints für diese Spalten: 1 für die Spalten aus spec, sonst 0.
    spec: True/1 -> MONOTONE_DEFAULT, Text 'a+b' oder Liste -> diese Spalten. Unbekannte Spalten -> ValueError.
    """
    if spec is True or (isinstance(spec, (int, float)) and not isinstance(spec, bool) and spec == 1):
        names = list(MONOTONE_DEFAULT)
    elif isinstance(spec, str):
        names = [s.strip() for s in spec.split('+') if s.strip()]
    else:
        names = list(spec)
    features = list(features)
    missing = [n for n in names if n not in features]
    if missing or not names:
        raise ValueError(f"monotone: Spalten {missing or names} fehlen in den Features")
    if any(not n.endswith('_diff') and not n.endswith('_prob_a') for n in names):
        # _a/_b-Spalten tauschen beim Spiegeln die Plätze; ein Constraint nur auf einer Seite wäre nicht symmetrisch
        raise ValueError("monotone: nur _diff- und _prob_a-Spalten (spiegelsymmetrisch)")
    chosen = set(names)
    return [1 if f in chosen else 0 for f in features]


def level_weights(matches, index, weights):
    """
    Zeilengewicht je match_id in index (Reihenfolge wie index) aus der Spalte 'level' von matches; Level ohne Eintrag
    in weights (z.B. itf) bekommen 1. None, wenn alle Gewichte 1 sind (dann ändert sich am Training nichts).
    Das Level ist die Turnierkategorie und vor dem Match bekannt.
    """
    weights = {k: float(v) for k, v in (weights or {}).items()}
    if all(v == 1.0 for v in weights.values()):
        return None
    if any(v <= 0 for v in weights.values()):
        raise ValueError(f"Level-Gewichte müssen positiv sein: {weights}")
    if 'level' in matches:
        level = matches.drop_duplicates('match_id').set_index('match_id')['level'].reindex(index)
    else:
        level = pd.Series('main', index=index)
    level = level.fillna('main').replace('', 'main')
    return level.map(weights).fillna(1.0).to_numpy(float)


def _text(v):
    return f"{v:g}" if isinstance(v, float) else str(v)


def variant_name(config, prefix='gbdt'):
    """{'num_leaves': 31, 'lambda_l1': 0.1} -> 'gbdt:num_leaves=31:lambda_l1=0.1' (Schlüssel in der Reihenfolge von SPACE)."""
    keys = [k for k in SPACE if k in config] + [k for k in config if k not in SPACE]
    return prefix + ''.join(f":{k}={_text(config[k])}" for k in keys)


def sample_configs(n=MAX_CONFIGS, seed=SEARCH_SEED, space=None, skip_default=True):
    """
    n verschiedene Konfigurationen aus space, zufällig, aber fest (seed). Nur die Abweichungen vom Standard stehen in
    der Konfiguration, damit die Namen kurz bleiben; der Standard selbst ist die Basis 'gbdt' und wird übersprungen.
    """
    space = space or SPACE
    if n > MAX_CONFIGS:
        raise ValueError(f"#52 erlaubt höchstens {MAX_CONFIGS} Konfigurationen")
    rng = np.random.default_rng(seed)
    total = int(np.prod([len(v) for v in space.values()]))
    out, seen = [], set()
    while len(out) < min(n, total - int(skip_default)):
        full = {k: v[rng.integers(len(v))] for k, v in space.items()}
        key = tuple(full.values())
        if key in seen:
            continue
        seen.add(key)
        diff = {k: v for k, v in full.items() if DEFAULT.get(k) != v}
        if skip_default and not diff:
            continue
        out.append(diff)
    return out


def search_variants(n=MAX_CONFIGS, seed=SEARCH_SEED, prefix='gbdt'):
    """Variantennamen der Suche, z.B. für --variants im Experiment-Runner."""
    return [variant_name(c, prefix) for c in sample_configs(n, seed)]


# Einzelexperimente neben der Suche (#52, Punkte 3 und 4)
LEVEL_VARIANTS = ['gbdt:main_weight=2', 'gbdt:main_weight=4']
MONOTONE_VARIANTS = ['gbdt:monotone=1']
