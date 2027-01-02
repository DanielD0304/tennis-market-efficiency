"""
Stufe 2 der Modell-Leiter: LightGBM auf der flachen Feature-Tabelle (features.feature_table) plus den
Elo2-Features (elo.elo2_features, in prepare_matches auf A/B gedreht).

Training:
  - Jede Zeile kommt zweimal vor, einmal gespiegelt (A <-> B, Label umgedreht). Vorhersage symmetrisch:
    p = (p(A, B) + 1 - p(B, A)) / 2, damit die A/B-Position keine Rolle spielt.
  - Early Stopping auf einem zeitlich späteren Validierungsfenster (die letzten val_months der Historie),
    danach Kalibrierung (Platt oder Isotonic) auf genau diesem Fenster.
  - refit_all (Standard): Danach werden die Bäume mit der gefundenen Rundenzahl (hochgerechnet auf die größere Datenmenge)
    noch einmal auf Training + Validierungsfenster gefittet, damit die jüngsten val_months nicht fehlen. Der
    Kalibrator bleibt der aus dem ersten Schritt, weil nur dessen Vorhersagen für das Fenster out-of-sample sind.
    Gemessen im Walk-forward 2024-2026 (ATP, 104.065 Matches): Log Loss 0,5745 -> 0,5723, in 11 von 12 Quartalen
    besser, vor allem ITF (-0,0032). Haupttour mit scharfem Preis: 0,6029 -> 0,6026 (nicht signifikant).
  - Im Walk-forward wird nur pro refit-Periode (Quartal oder Jahr) neu gefittet, immer nur auf Matches
    vor dem Testfenster.

Standardmodell (#47, #68): FEATURES plus die Feature-Gruppen der Tour aus feature_groups.DEFAULT_GROUPS (ATP activity +
context + speed, WTA serve + elox + activity) mit Vorgeschichte ab feature_groups.DEFAULT_HISTORY (2005). Die Historie
gilt im Live-Training (main), im Live-Pfad und in den CLIs von Backtest und Runner (#123).
Backtest, Experiment-Runner und Live-Training nehmen die Gruppen von dort; die Tour kommt aus den
Matches (predictors.tour_of), ohne Tour (tour=None, z.B. in Tests mit GBDTPredictor direkt) gibt es keine Gruppen.

Varianten (#37): Im Backtest und im Experiment-Runner heißt ein Modell 'gbdt.<gruppe>.<gruppe>:<key>=<wert>', z.B.
'gbdt:seed=1' oder 'gbdt.form:num_leaves=31'. Gruppen sind Zusatz-Features (src/feature_groups.py, #47) und kommen zu
den Standardgruppen der Tour hinzu: auf WTA ist 'gbdt.form' serve + elox + activity + form und 'gbdt.elox' dasselbe Modell
wie 'gbdt'. Die Pseudo-Gruppe 'plain' lässt die Standardgruppen weg: 'gbdt.plain' ist das Modell vor #47 (nur FEATURES),
'gbdt.plain.serve' entspricht dem früheren 'gbdt.serve' (so lassen sich die Log-Zeilen vom 18.12.2026 nachrechnen).
key=wert setzt ein Feld von GBDTParams (unbekannte Schlüssel landen in GBDTParams.extra und gehen an LightGBM) oder
einen der PREDICTOR_KEYS. Alle gbdt-Modelle eines Laufs teilen sich eine Feature-Tabelle (SharedTable) mit den Spalten
aller Gruppen, die über src/cache.py zwischen Läufen gespeichert werden kann (die Gruppen stehen im Schlüssel).

    python -m src.models.gbdt --tour atp    # Live-Modell auf allen Daten -> models/gbdt_atp.pkl
"""
import ast
import os
import pickle
from dataclasses import asdict, dataclass, field, fields

import numpy as np
import pandas as pd

from ..evaluation.predictors import Predictor, playable
from ..feature_groups import (DEFAULT_GROUPS, default_gaps, default_groups, default_history, group_columns,  # noqa: F401
                              normalize_groups)
from ..features import FEATURE_COLUMNS, FeatureBuilder, fill_features, table_frame
from .calibration import make_calibrator

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ELO2_FEATURES = [f'{c}_{x}' for c in ('elo2', 'elo2_surf', 'elo2_mix', 'elo2_n') for x in ('a', 'b', 'diff')] \
    + ['elo2_prob_a']
FEATURES = FEATURE_COLUMNS + ELO2_FEATURES
REFIT = {'month': 'M', 'quarter': 'Q', 'year': 'Y'}
# Feature-Matrix und Trainingsdaten (#80). float64 hält die Vorhersagen bitgleich zum Stand davor. float32 spart im
# ATP-Walk-forward nur noch rund 0,35 GB Spitzenspeicher (2,2 -> 1,9 GB je Schritt), ändert aber das Binning von
# LightGBM (gerundete Werte fallen zusammen) und damit die Bäume: auf den erfundenen Matches der Tests bis 0,04 in p.
# Ein Wechsel auf float32 ist deshalb eine Modelländerung und wird nach docs/EXPERIMENTS.md gemessen.
DTYPE = np.float64


def model_path(tour):
    return os.path.join(REPO_ROOT, 'models', f'gbdt_{tour}.pkl')


def gbdt_table(matches, builder=None, groups=(), gaps=None):
    """
    Feature-Tabelle für LightGBM: feature_table + Elo2 (Stand vor dem Match), Index wie matches. Alle FEATURES liegen
    als ein Block (DTYPE) in einem vorab angelegten Array (#80): keine Zeilen-Dicts, und GBDTPredictor nimmt ihn als
    Sicht ohne Kopie. Zusatzgruppen (#47) stehen dahinter, in der Reihenfolge von group_columns. gaps: Umgang mit
    Matches ohne Spielstand (features.SCORE_GAPS, #42), Standard je Tour aus DEFAULT_GAPS, nur ohne eigenen builder.
    """
    builder = builder if builder is not None else FeatureBuilder(normalize_groups(groups), gaps)
    extra = getattr(builder, 'extra', None)
    columns = FEATURES + (extra.columns if extra is not None else [])
    values = np.empty((len(matches), len(columns)), DTYPE)
    fill_features(matches, builder, values, extra_at=len(FEATURES))
    n = len(FEATURE_COLUMNS)
    for j, c in enumerate(ELO2_FEATURES):
        values[:, n + j] = _elo2_column(matches, c)
    if DTYPE == np.float32:
        flip = swap_plan(columns)[1]
        values[:, flip] = on_grid(values[:, flip])
    table = table_frame(matches, values, columns)
    table.index = matches.index
    return table


# Schlüssel in 'gbdt:<key>=<wert>', die den Predictor statt GBDTParams einstellen
PREDICTOR_KEYS = {'seeds': 'n_seeds', 'n_seeds': 'n_seeds', 'half_life': 'half_life_years',
                  'half_life_years': 'half_life_years', 'val_months': 'val_months', 'calibration': 'calibration',
                  'refit_all': 'refit_all'}


def _value(text):
    """'31' -> 31, '0.05' -> 0.05, 'True' -> True, sonst der Text."""
    try:
        return ast.literal_eval(text)
    except (ValueError, SyntaxError):
        return text


def parse_overrides(items):
    """['seed=1', 'num_leaves=31'] -> {'seed': 1, 'num_leaves': 31}."""
    out = {}
    for item in items:
        key, sep, value = item.partition('=')
        if not sep or not key.strip():
            raise ValueError(f"Einstellung {item!r} hat nicht die Form key=wert")
        out[key.strip()] = _value(value.strip())
    return out


# Pseudo-Gruppe im Variantennamen: ohne die Standardgruppen der Tour ('gbdt.plain' = Modell vor #47)
PLAIN = 'plain'


def parse_variant(name):
    """
    'gbdt' -> ((), {}), 'gbdt.serve.form:seed=1' -> (('serve', 'form'), {'seed': 1}); None, wenn der Name kein gbdt-Modell
    ist. Unbekannte Gruppen lösen ValueError aus. Die Gruppen sind die im Namen, ohne 'plain' und ohne die Standardgruppen
    der Tour (die ergänzt variant_groups).
    """
    head, *settings = name.split(':')
    model, *groups = head.split('.')
    if model != 'gbdt':
        return None
    return normalize_groups([g for g in groups if g != PLAIN]), parse_overrides(settings)


def variant_groups(name, tour=None):
    """
    Gruppen, die das Modell 'name' auf der Tour tatsächlich nutzt: Standardgruppen der Tour plus die im Namen, mit 'plain'
    nur die im Namen. variant_groups('gbdt.form', 'atp') -> ('form', 'elox'), variant_groups('gbdt.plain', 'atp') -> ().
    """
    parsed = parse_variant(name)
    if parsed is None:
        raise ValueError(f"{name} ist keine gbdt-Variante")
    plain = PLAIN in name.split(':')[0].split('.')[1:]
    return normalize_groups((() if plain else default_groups(tour)) + parsed[0])


def split_overrides(overrides):
    """{'seed': 1, 'seeds': 3, 'max_bin': 63} -> (GBDTParams-Felder und extra, Predictor-Argumente)."""
    names = {f.name for f in fields(GBDTParams)} - {'extra'}
    params, extra, predictor = {}, {}, {}
    for key, value in overrides.items():
        if key in PREDICTOR_KEYS:
            predictor[PREDICTOR_KEYS[key]] = value
        elif key in names:
            params[key] = value
        else:
            extra[key] = value
    return params, extra, predictor


def make_params(overrides=None, base=None):
    """GBDTParams mit den Feldern aus overrides, unbekannte Schlüssel in extra."""
    params, extra, _ = split_overrides(overrides or {})
    p = base or GBDTParams()
    return GBDTParams(**{**asdict(p), **params, 'extra': {**p.extra, **extra}})


class SharedTable:
    """
    Eine Feature-Tabelle für alle gbdt-Modelle eines Laufs: Sie enthält die Spalten aller angeforderten Gruppen und wird
    pro Match-Tabelle nur einmal gebaut. Jedes Modell liest daraus seine eigenen Spalten.
    cache_key: Wenn gesetzt, wird die Tabelle unter data/cache/ mit diesem Schlüssel (plus Gruppen) gespeichert und beim
    nächsten Lauf mit gleichem Schlüssel geladen statt neu gebaut (siehe evaluation/experiment.py).
    source: vorbereitete Matches, aus denen die Tabelle statt aus den Matches des Walk-forward gebaut wird (Obermenge,
    z.B. mit längerer Historie, src/history.py, #53). gaps: Umgang mit Matches ohne Spielstand (#42).
    """

    def __init__(self, groups=(), cache_key=None, cache_name='gbdt_table', cache_root=None, log=print, source=None,
                 gaps=None):
        self.groups = normalize_groups(groups)
        self.source, self.gaps = source, gaps
        self.cache_key, self.cache_name, self.cache_root, self.log = cache_key, cache_name, cache_root, log
        self.built = 0  # wie oft die Tabelle gebaut (nicht geladen) wurde
        self._for, self._table = None, None

    def add(self, groups):
        self.groups = normalize_groups(self.groups + normalize_groups(groups))

    def _build(self, matches):
        self.built += 1
        table = gbdt_table(matches, groups=self.groups, gaps=self.gaps).set_index('match_id')
        dup = table.index.duplicated()
        return table[~dup] if dup.any() else table

    def get(self, matches):
        if self._for is matches:
            return self._table
        table = None
        if self.cache_key is not None:
            from .. import cache
            key = {**self.cache_key, 'groups': self.groups}
            table = cache.load(self.cache_name, key, root=self.cache_root, log=self.log)
            if table is not None and not pd.Index(matches['match_id']).isin(table.index).all():
                self.log("  Feature-Tabelle im Cache passt nicht zu den Matches, wird neu gebaut")
                table = None
            if table is not None:
                self.log(f"  Feature-Tabelle aus dem Cache ({len(table)} Zeilen)")
            else:
                table = self._build(matches if self.source is None else self.source)
                cache.save(self.cache_name, key, table, root=self.cache_root, log=self.log)
        else:
            table = self._build(matches if self.source is None else self.source)
        self._for, self._table = matches, table
        return table


def _elo2_column(matches, col):
    """Elo2-Feature aus prepare_matches in float64, die Differenz wie in add_elo2."""
    def get(c):
        return matches[c].to_numpy(float) if c in matches else np.full(len(matches), np.nan)
    if col.endswith('_diff'):
        return get(col[:-len('_diff')] + '_a') - get(col[:-len('_diff')] + '_b')
    return get(col)


def add_elo2(table, matches):
    for c in ('elo2', 'elo2_surf', 'elo2_mix', 'elo2_n'):
        a = matches[f'{c}_a'] if f'{c}_a' in matches else np.nan
        b = matches[f'{c}_b'] if f'{c}_b' in matches else np.nan
        table[f'{c}_a'], table[f'{c}_b'] = a, b
        table[f'{c}_diff'] = table[f'{c}_a'] - table[f'{c}_b']
    table['elo2_prob_a'] = matches['elo2_prob_a'] if 'elo2_prob_a' in matches else np.nan
    return table


def swap(X):
    """Gleiche Matches aus Sicht von B: _a <-> _b, _diff negiert, Wahrscheinlichkeiten für A -> 1 - p."""
    out = X.copy()
    cols = set(X.columns)
    for c in X.columns:
        if c.endswith('_a') and c[:-2] + '_b' in cols:
            out[c], out[c[:-2] + '_b'] = X[c[:-2] + '_b'], X[c]
        elif c.endswith('_a'):  # h2h_pct_a, elo_prob_a, elo2_prob_a
            out[c] = 1 - X[c]
        elif c.endswith('_diff'):
            out[c] = -X[c]
    return out


def swap_plan(columns):
    """
    swap als Index-Plan für eine Matrix mit diesen Spalten: (Quellspalte je Spalte, Spalten mit 1 - x, Spalten mit -x).
    Spiegelt dieselben Spalten wie swap, nur ohne DataFrame-Kopien.
    """
    columns = list(columns)
    pos = {c: i for i, c in enumerate(columns)}
    source, flip, negate = list(range(len(columns))), [], []
    for i, c in enumerate(columns):
        if c.endswith('_a') and c[:-2] + '_b' in pos:
            j = pos[c[:-2] + '_b']
            source[i], source[j] = j, i
        elif c.endswith('_a'):
            flip.append(i)
        elif c.endswith('_diff'):
            negate.append(i)
    return np.array(source), np.array(flip, dtype=int), np.array(negate, dtype=int)


# Nur mit DTYPE float32: Wahrscheinlichkeiten (Spalten, die swap zu 1 - x spiegelt) liegen auf dem Raster 2^-24, dort
# ist 1 - x in float32 exakt, also 1 - (1 - x) == x. Ohne Raster weicht 1 - (1 - x) in float32 um ein ulp ab, und
# LightGBM legt Schwellen auch zwischen Werte, die nur ein float32-ulp auseinanderliegen (z.B. h2h_pct_a = 1/3 und
# 1 - 2/3); die symmetrische Vorhersage wäre dann nicht mehr exakt symmetrisch. Abweichung vom Wert höchstens 3e-8.
GRID = 2.0 ** 24


def on_grid(values):
    """Werte auf das Raster 2^-24 runden (float32, NaN bleibt NaN)."""
    return (np.round(np.asarray(values, np.float64) * GRID) / GRID).astype(DTYPE)


def swap_into(X, out, plan):
    """Gespiegelte Zeilen von X (Matrix) nach out schreiben, plan aus swap_plan."""
    source, flip, negate = plan
    np.take(X, source, axis=1, out=out)
    out[:, flip] = 1 - out[:, flip]
    out[:, negate] = -out[:, negate]
    return out


@dataclass
class GBDTParams:
    learning_rate: float = 0.03
    num_leaves: int = 15
    min_data_in_leaf: int = 200
    feature_fraction: float = 0.8
    bagging_fraction: float = 0.8
    bagging_freq: int = 1
    lambda_l2: float = 1.0
    # 2000 reichte bei WTA nicht: dort lief das Training in 10 von 12 Quartalen bis an die Grenze. Mit 6000 stoppt es
    # bei 1800 bis 2500 Runden, der Gewinn ist aber klein (WTA 2024-2026: Log Loss 0,5415 -> 0,5414).
    max_rounds: int = 4000
    early_stopping: int = 100
    seed: int = 0
    num_threads: int = 0
    extra: dict = field(default_factory=dict)

    def lgb(self):
        return {'objective': 'binary', 'metric': 'binary_logloss', 'verbose': -1,
                'learning_rate': self.learning_rate, 'num_leaves': self.num_leaves,
                'min_data_in_leaf': self.min_data_in_leaf, 'feature_fraction': self.feature_fraction,
                'bagging_fraction': self.bagging_fraction, 'bagging_freq': self.bagging_freq,
                'lambda_l2': self.lambda_l2, 'seed': self.seed, 'deterministic': True,
                'num_threads': self.num_threads, **self.extra}


class GBDTModel:
    """
    LightGBM + symmetrische Vorhersage + Kalibrierung auf dem Validierungsfenster.
    half_life_years: Gewicht einer Trainingszeile = 0,5 ^ (Alter in Jahren / half_life_years), Alter gegen das jüngste
    Match der Historie (None = alle gleich). n_seeds: so viele Modelle mit verschiedenen Seeds, Vorhersage gemittelt;
    Rundenzahl und Kalibrator stammen vom ersten.
    Beides ist standardmäßig aus. Gemessen im Walk-forward 2024-2026 (ATP, 104.065 Matches, gegen refit_all allein mit
    Log Loss 0,5723): Halbwertszeit 3 Jahre +0,0000 insgesamt und +0,0012 auf der Haupttour (schlechter), 3 Seeds
    zusätzlich -0,0001. Ein Level-Feature (main/challenger/itf) brachte +0,0002 und ist deshalb nicht eingebaut; die
    Runde fehlt 2026 bei den meisten Challenger- und ITF-Matches und live.
    """

    def __init__(self, params=None, calibration='platt', features=FEATURES, refit_all=False, half_life_years=None,
                 n_seeds=1):
        self.params = params or GBDTParams()
        self.calibration = calibration
        self.refit_all = refit_all
        self.half_life_years = half_life_years
        self.n_seeds = max(int(n_seeds), 1)
        self.features = list(features)
        self.boosters = []
        self.calibrator = make_calibrator(calibration)
        self.best_iteration = None
        self.n_rows = 0  # Matches, auf denen die Bäume gefittet sind (ohne Spiegelung)
        # Feature-Gruppen (feature_groups.py), mit denen train_live das Modell gebaut hat; None = unbekannt (Datei
        # von vor #47 oder Modell nicht aus train_live)
        self.groups = None
        # Erstes Jahr der Vorgeschichte, mit der train_live die Tabelle gebaut hat (Rezept history=, #53, #68); None =
        # unbekannt (Datei von vor #68) oder ab config.data_years_start
        self.history = None
        # Umgang mit Matches ohne Spielstand, mit dem train_live die Tabelle gebaut hat (features.SCORE_GAPS, #42)
        self.gaps = 'half'

    @property
    def booster(self):
        return self.boosters[0] if self.boosters else None

    def _matrix(self, X):
        """
        Feature-Matrix als DTYPE: DataFrame -> Spalten self.features, ndarray wird so genommen (gleiche Spalten).
        Bei float32 Wahrscheinlichkeits-Spalten auf das Raster (on_grid); Werte aus gbdt_table liegen schon darauf.
        """
        if isinstance(X, pd.DataFrame):
            X = X[self.features]
        X = np.asarray(X, dtype=DTYPE)
        flip = swap_plan(self.features)[1]
        if DTYPE == np.float32 and len(flip) and len(X):
            gridded = on_grid(X[:, flip])
            if not np.array_equal(gridded, X[:, flip], equal_nan=True):
                X = X.copy()
                X[:, flip] = gridded
        return X

    def _augment(self, parts, y):
        """
        Zeilen aus parts (Matrizen, nacheinander) plus dieselben gespiegelt, in einem vorab angelegten Array.
        Statt concat(X, swap(X)) mit DataFrame-Kopien: so liegt die Trainingsmenge nur einmal im Speicher.
        """
        parts = [self._matrix(X) for X in parts]
        n = sum(len(X) for X in parts)
        out = np.empty((2 * n, len(self.features)), DTYPE)
        plan = swap_plan(self.features)
        i = 0
        for X in parts:
            out[i:i + len(X)] = X
            swap_into(X, out[n + i:n + i + len(X)], plan)
            i += len(X)
        y = np.asarray(y, float)
        return out, np.concatenate([y, 1 - y])

    def _weights(self, dates, ref):
        """Zeitgewichte für die gespiegelte Tabelle (None ohne half_life_years oder ohne Datum)."""
        if not self.half_life_years or dates is None:
            return None
        age = (ref - pd.to_datetime(pd.Series(dates))).dt.days.to_numpy(float) / 365.25
        w = 0.5 ** (np.clip(age, 0, None) / self.half_life_years)
        return np.concatenate([w, w])

    def _dataset(self, parts, y, dates, ref):
        import lightgbm as lgb
        Xa, ya = self._augment(parts, y)
        return lgb.Dataset(Xa, ya, weight=self._weights(dates, ref), feature_name=self.features, free_raw_data=True)

    def _train(self, data, rounds, seed_offset=0, **kwargs):
        import lightgbm as lgb
        params = self.params.lgb()
        params['seed'] = params['seed'] + seed_offset
        return lgb.train(params, data, num_boost_round=rounds, **kwargs)

    def fit(self, X_train, y_train, X_val, y_val, dates_train=None, dates_val=None):
        import lightgbm as lgb
        has_dates = dates_train is not None and (dates_val is not None or not len(X_val))
        ref = max([pd.to_datetime(pd.Series(d)).max() for d in (dates_train, dates_val) if d is not None and len(d)],
                  default=None) if has_dates else None
        if not has_dates:
            dates_train = dates_val = None
        X_train, X_val = self._matrix(X_train), self._matrix(X_val)
        train_set = self._dataset([X_train], y_train, dates_train, ref)
        self.n_rows = len(X_train)
        if not len(X_val):
            # Ohne Validierungsfenster: feste, vorsichtige Rundenzahl und keine Kalibrierung
            self.best_iteration = 300
            self.boosters = [self._train(train_set, 300, k) for k in range(self.n_seeds)]
            return self
        Xv, yv = self._augment([X_val], y_val)
        valid = lgb.Dataset(Xv, yv, reference=train_set, feature_name=self.features)
        del Xv
        first = self._train(train_set, self.params.max_rounds, valid_sets=[valid],
                            callbacks=[lgb.early_stopping(self.params.early_stopping, verbose=False)])
        self.best_iteration = first.best_iteration or self.params.max_rounds
        self.boosters = [first]
        self.calibrator.fit(self.predict_raw(X_val), y_val)
        if self.refit_all and len(X_train):
            # Mehr Daten vertragen mehr Runden: Rundenzahl mit der Datenmenge hochrechnen
            self.best_iteration = int(round(self.best_iteration * (len(X_train) + len(X_val)) / len(X_train)))
            self.n_rows = len(X_train) + len(X_val)
            y_all = np.concatenate([np.asarray(y_train, float), np.asarray(y_val, float)])
            d_all = pd.concat([pd.Series(dates_train), pd.Series(dates_val)]) if has_dates else None
            # Das erste Modell hält die gebinnten Trainingsdaten: vor dem Refit freigeben (#80)
            del first, train_set, valid
            self.boosters = []
            # Datensatz je Seed neu: LightGBM gibt die Rohdaten nach dem ersten Training frei
            self.boosters = [self._train(self._dataset([X_train, X_val], y_all, d_all, ref), self.best_iteration, k)
                             for k in range(self.n_seeds)]
        else:
            self.boosters += [self._train(self._dataset([X_train], y_train, dates_train, ref), self.best_iteration, k)
                              for k in range(1, self.n_seeds)]
        return self

    def predict_raw(self, X):
        X = self._matrix(X)
        Xs = swap_into(X, np.empty_like(X), swap_plan(self.features))
        p = [(b.predict(X, num_iteration=self.best_iteration)
              + 1 - b.predict(Xs, num_iteration=self.best_iteration)) / 2 for b in self.boosters]
        return np.mean(p, axis=0)

    def predict(self, X):
        return self.calibrator.predict(self.predict_raw(X))

    def importance(self, kind='gain'):
        gain = np.mean([b.feature_importance(importance_type=kind) for b in self.boosters], axis=0)
        return pd.Series(gain / max(gain.sum(), 1e-12), index=self.booster.feature_name())

    def save(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'wb') as f:
            pickle.dump({'boosters': [b.model_to_string() for b in self.boosters], 'calibrator': self.calibrator,
                         'calibration': self.calibration, 'features': self.features,
                         'params': asdict(self.params), 'best_iteration': self.best_iteration,
                         'refit_all': self.refit_all, 'half_life_years': self.half_life_years,
                         'n_seeds': self.n_seeds, 'groups': self.groups, 'history': self.history,
                         'gaps': self.gaps}, f)

    @classmethod
    def load(cls, path):
        import lightgbm as lgb
        with open(path, 'rb') as f:
            d = pickle.load(f)
        m = cls(GBDTParams(**d['params']), d['calibration'], d['features'], d.get('refit_all', False),
                d.get('half_life_years'), d.get('n_seeds', 1))
        # Ältere Dateien kennen nur ein Modell ('booster')
        m.boosters = [lgb.Booster(model_str=b) for b in d.get('boosters') or [d['booster']]]
        m.calibrator, m.best_iteration = d['calibrator'], d['best_iteration']
        m.groups = tuple(d['groups']) if d.get('groups') is not None else None  # fehlt in Dateien von vor #47
        m.history = d.get('history')  # fehlt in Dateien von vor #68
        m.gaps = d.get('gaps', 'half')  # fehlt in Dateien von vor #42
        return m


def split_by_time(dates, val_months):
    """Grenze zwischen Training und Validierung: die letzten val_months vor dem Ende der Daten."""
    return dates.max() - pd.DateOffset(months=val_months)


def fit_on_history(table, labels, dates, params=None, calibration='platt', val_months=12, refit_all=True,
                   half_life_years=None, n_seeds=1, features=FEATURES, rows=None):
    """
    Training < Grenze < Validierung (zeitlich danach), alles aus der übergebenen Historie.
    table: DataFrame mit den Spalten features oder Matrix (DTYPE) mit genau diesen Spalten. rows: Zeilenpositionen der
    Historie in table (labels und dates gehören dann zu rows); so wird die Historie nicht erst als Ganzes kopiert.
    """
    dates = pd.Series(dates).reset_index(drop=True) if not isinstance(dates, pd.Series) else dates
    labels = np.asarray(labels, float)
    cut = split_by_time(dates, val_months)
    train, val = (dates <= cut).to_numpy(), (dates > cut).to_numpy()
    model = GBDTModel(params, calibration, features, refit_all, half_life_years, n_seeds)
    if rows is None:
        take = (lambda m: table[m]) if isinstance(table, pd.DataFrame) else (lambda m: table[np.flatnonzero(m)])
    else:
        rows = np.asarray(rows)
        take = (lambda m: table[rows[m]])
    return model.fit(take(train), labels[train], take(val), labels[val], dates[train], dates[val])


class GBDTPredictor(Predictor):
    """
    Walk-forward-Adapter. prepare(matches) baut die Feature-Tabelle einmal für alle Matches (jede Zeile
    nur aus Matches davor), fit(history) merkt sich die Historie, gefittet wird beim ersten Fenster
    einer neuen refit-Periode (refit = 'month' | 'quarter' | 'year').
    name, groups, shared: Variante mit Zusatzgruppen, die ihre Tabelle mit den anderen gbdt-Modellen teilt. groups sind
    hier alle Gruppen des Modells (die Standardgruppen der Tour ergänzt make_gbdt, nicht der Konstruktor).
    """
    name = "gbdt"

    def __init__(self, refit='quarter', val_months=12, calibration='platt', params=None, min_train=2000,
                 refit_all=True, half_life_years=None, n_seeds=1, name=None, groups=(), shared=None):
        super().__init__()
        self.name = name or self.name
        self.groups = normalize_groups(groups)
        self.features = FEATURES + group_columns(self.groups)
        self.shared = shared if shared is not None else SharedTable()
        self.shared.add(self.groups)
        if refit not in REFIT:
            raise ValueError(f"refit muss einer von {', '.join(REFIT)} sein")
        self.refit, self.val_months, self.calibration = refit, val_months, calibration
        self.refit_all, self.half_life_years, self.n_seeds = refit_all, half_life_years, n_seeds
        self.params = params or GBDTParams()
        self.min_train = min_train
        self.table = None
        self.model = None
        self.period = None
        self.history_ids = None
        self.fits = []  # (Periode, Trainingsende, n, beste Runde, Importance)
        self.recipe = None  # Datenstand der Variante (src/history.py, #53), gesetzt von make_gbdt

    def prepare(self, matches):
        if self.recipe and self.shared.source is None:
            raise RuntimeError(f"{self.name} braucht einen eigenen Datenstand ({self.recipe.tag}): nur über den "
                               f"Experiment-Runner oder Backtest (history.load_recipes, attach_sources)")
        self.table = self.shared.get(matches)
        # Matrix der eigenen Spalten (bei der Standardtabelle eine Sicht auf den Feature-Block, keine Kopie), dazu
        # Datum und Label je Zeile; _train und predict greifen über Zeilenpositionen zu statt über .loc-Kopien (#80)
        self._X = self.table[self.features].to_numpy(DTYPE)
        self._dates = self.table['date'].to_numpy()
        self._labels = self.table['label'].to_numpy(float)

    def fit(self, history):
        super().fit(history)
        h = history[playable(history)]
        self.history_ids = h['match_id'].to_numpy()

    def _rows(self, ids):
        pos = self.table.index.get_indexer(ids)
        assert (pos >= 0).all(), "gbdt: Match fehlt in der Feature-Tabelle"
        return pos

    def _train(self, period):
        # Nur die eigenen Spalten: die geteilte Tabelle trägt auch die der anderen Varianten
        rows = self._rows(self.history_ids)
        dates = pd.Series(self._dates[rows])
        assert dates.max() <= self.fit_max_date, "gbdt: Trainingszeilen nach dem Ende der Historie"
        self.model = fit_on_history(self._X, self._labels[rows], dates, self.params, self.calibration,
                                    self.val_months, self.refit_all, self.half_life_years, self.n_seeds,
                                    self.features, rows=rows)
        self.period = period
        self.fits.append({'period': str(period), 'train_until': dates.max(), 'n': len(rows),
                          'best_iteration': self.model.best_iteration, 'importance': self.model.importance()})

    def predict(self, window):
        if self.table is None:
            raise RuntimeError("GBDTPredictor.prepare(matches) zuerst aufrufen")
        self._check_no_leakage(window)
        if len(window) == 0:
            return np.array([])
        period = pd.Period(window['date'].min(), REFIT[self.refit])
        if self.model is None or period != self.period:
            if len(self.history_ids) < self.min_train:
                return np.full(len(window), np.nan)
            self._train(period)
        return self.model.predict(self._X[self._rows(window['match_id'])])

    def importance(self):
        """Mittlerer Gain-Anteil je Feature über alle Fits, absteigend."""
        if not self.fits:
            return pd.Series(dtype=float)
        return pd.concat([f['importance'] for f in self.fits], axis=1).mean(axis=1).sort_values(ascending=False)


def make_gbdt(name, refit='quarter', shared=None, overrides=None, tour=None):
    """
    GBDTPredictor zu einem Modellnamen ('gbdt', 'gbdt.form:seed=1') auf einer Tour (Gruppen siehe variant_groups).
    overrides: Einstellungen für alle Varianten (--params im Experiment-Runner), die Einstellungen im Namen gehen vor.
    Das Basismodell 'gbdt' bekommt keine overrides: es ist das Standardmodell der Tour.
    """
    from ..history import split_recipe
    _, own = parse_variant(name)
    settings = {**(overrides or {}), **own} if name != 'gbdt' else {}
    recipe, settings = split_recipe(settings)  # history/elo2 stellen den Datenstand ein, nicht LightGBM
    _, _, predictor = split_overrides(settings)
    model = GBDTPredictor(refit=refit, params=make_params(settings), name=name, groups=variant_groups(name, tour),
                          shared=shared, **predictor)
    model.recipe = recipe
    return model


def train_live(matches, params=None, calibration='platt', val_months=12, refit_all=True, half_life_years=None,
               n_seeds=1, groups=None, train_from=None, history=None):
    """
    Live-Modell auf allen gespielten Matches (Ausgabe von prepare_matches, eine Tour). groups: Feature-Gruppen, Standard
    (None) die der Tour aus DEFAULT_GROUPS. Das Modell merkt sich seine Gruppen (GBDTModel.groups), predict.py prüft sie.
    train_from: trainiert wird nur auf Matches ab diesem Turnierjahr; die Matches davor sind nur Vorgeschichte für
    Ratings und Features (Rezept history=, src/history.py, #53). history: erstes Jahr dieser Vorgeschichte, das Modell
    merkt es sich (GBDTModel.history), predict.py prüft es gegen feature_groups.live_history(). Mit fehlenden
    Spielständen geht die Tabelle um wie auf der Tour üblich (DEFAULT_GAPS, GBDTModel.gaps).
    """
    from ..evaluation.predictors import tour_of
    from ..history import tourney_year
    tour = tour_of(matches)
    groups = default_groups(tour) if groups is None else normalize_groups(groups)
    gaps = default_gaps(tour or 'atp')  # ohne Tour wie im FeatureBuilder
    table = gbdt_table(matches, groups=groups, gaps=gaps)
    keep = playable(matches).to_numpy(bool)
    if train_from is not None:
        keep = keep & (tourney_year(matches) >= train_from).to_numpy(bool)
    rows = table[keep]
    model = fit_on_history(rows, rows['label'].to_numpy(float), rows['date'], params, calibration, val_months,
                           refit_all, half_life_years, n_seeds, features=FEATURES + group_columns(groups))
    model.groups, model.history, model.gaps = groups, history, gaps
    return model


def main(argv=None):
    import argparse

    from ..config import default_config
    from ..evaluation.predictors import MODEL_COLUMNS, prepare_matches
    from ..history import load_long

    ap = argparse.ArgumentParser(description="LightGBM-Live-Modell auf allen Daten trainieren")
    ap.add_argument('--tour', default='atp')
    ap.add_argument('--calibration', default='platt')
    ap.add_argument('--val-months', type=int, default=12)
    ap.add_argument('--no-refit-all', action='store_true',
                    help="Bäume nur auf den Daten vor dem Validierungsfenster fitten (Stand vor November 2026)")
    ap.add_argument('--half-life', type=float, default=None,
                    help="Zeitgewichte: Halbwertszeit in Jahren (Standard: alle Matches gleich)")
    ap.add_argument('--seeds', type=int, default=1, help="So viele Modelle mit verschiedenen Seeds mitteln")
    ap.add_argument('--no-refresh', action='store_true')
    args = ap.parse_args(argv)
    # Vorgeschichte ab DEFAULT_HISTORY (vor update_data.FIRST_YEAR aus data/matches_from<jahr>.csv), trainiert wird ab
    # config.data_years_start: wie die Variante gbdt:history=<jahr> im Experiment-Runner (#53, #68)
    first = default_history(args.tour)
    df = load_long(first, None, args.tour, refresh=not args.no_refresh)
    groups = default_groups(args.tour)
    model = train_live(prepare_matches(df, columns=MODEL_COLUMNS), calibration=args.calibration, val_months=args.val_months,
                       refit_all=not args.no_refit_all, half_life_years=args.half_life, n_seeds=args.seeds,
                       groups=groups, train_from=default_config.data_years_start, history=first)
    path = model_path(args.tour)
    model.save(path)
    print(f"Gespeichert: {path} (beste Runde {model.best_iteration}, Gruppen {', '.join(groups) or 'keine'}, "
          f"Historie ab {first}, Training ab {default_config.data_years_start})")
    print(model.importance().sort_values(ascending=False).head(20).to_string(float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    main()
