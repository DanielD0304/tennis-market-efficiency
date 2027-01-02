"""
Einheitliches Interface für alle Vorhersagen: p = P(Spieler A gewinnt).

Spieler A ist pro Match pseudo-zufällig (fester Seed, Hash der match_id) Sieger oder Verlierer,
damit p nicht immer die Sieger-Wahrscheinlichkeit ist. Alle Quoten werden mit umgedreht.

Ein Predictor hat zwei Methoden:
    fit(history)     history = alle Matches mit Datum < Testfenster (vom Backtest erzwungen)
    predict(window)  -> np.ndarray mit p je Zeile (NaN = keine Vorhersage)
"""
import hashlib

import numpy as np
import pandas as pd

from ..chronology import chronological, match_dates
from ..data_loader import records
from ..elo import ELO2_COLUMNS, compute_elo_ratings, elo2_features
from ..feature_groups import RAW_COLUMNS

# Quoten-Spalten im Sieger/Verlierer-Format (tennis-data) -> Kürzel in A/B-Sicht
BOOKS = {'b365': ('B365W', 'B365L'), 'ps': ('PSW', 'PSL'), 'avg': ('AvgW', 'AvgL'), 'max': ('MaxW', 'MaxL'),
         'bfe': ('BFEW', 'BFEL')}
# Markt-Benchmark: Pinnacle, sonst Betfair Exchange (Pinnacle fehlt bei tennis-data seit Februar 2026),
# sonst Durchschnittsquote. Die gewählte Quelle steht in market_source.
MARKET_SOURCES = ('ps', 'bfe', 'avg')
ORIENTATION_SEED = 42
MISSING_RANK = 9999
MATCH_ID_COLUMNS = ('tourney_date', 'tourney_id', 'tourney_name', 'round', 'winner_name', 'loser_name', 'match_num')
# Rohspalten, die prepare_matches selbst braucht (Reihenfolge, Elo, Elo2, A/B-Sicht, Quoten, Status)
PREPARE_COLUMNS = tuple(dict.fromkeys(MATCH_ID_COLUMNS + (
    'match_date', 'winner_rank', 'loser_rank', 'tour', 'level', 'status', 'score', 'surface', 'best_of',
    'tourney_level') + tuple(c for pair in BOOKS.values() for c in pair)))
# Rohspalten, die nach prepare_matches noch gelesen werden: FeatureBuilder (features.INPUT_COLUMNS) und die Ausgabe des
# Backtests (backtest.PREDICTION_COLUMNS). Mit prepare_matches(df, columns=MODEL_COLUMNS) fällt der Rest weg (#80):
# Statistikspalten, Rohquoten, Elo-Zwischenwerte. Wer weitere Rohspalten braucht (z.B. Aufschlag-Features aus #47),
# ergänzt sie hier. Setzung, Entry, Rang-Punkte, Feldgröße (#46) kommen über RAW_COLUMNS, die Größe steht hier wie
# Hand und Geburtsdatum. Alle bleiben in Sieger/Verlierer-Sicht, die A/B-Sicht bildet der Leser über label.
MODEL_COLUMNS = ('tour', 'level', 'tourney_name', 'surface', 'court', 'tourney_level', 'round', 'best_of', 'score',
                 'minutes', 'status', 'tourney_ioc', 'source', 'winner_ioc', 'winner_hand', 'winner_dob', 'winner_ht',
                 'loser_ioc', 'loser_hand', 'loser_dob', 'loser_ht') + tuple(RAW_COLUMNS)
# Zwischenspalten, die in der A/B-Sicht schon stecken (Elo, Elo2, Rang, Rohquoten); die Spalten für die Reihenfolge
# (chronology.py) bleiben, weil prepare_matches zum Schluss danach sortiert
_INTERMEDIATE = ('winner_elo', 'loser_elo', 'winner_elo_after', 'loser_elo_after', 'winner_rank', 'loser_rank') \
    + tuple(ELO2_COLUMNS) + tuple(c for pair in BOOKS.values() for c in pair)


# ---------------------------------------------------------------------- Daten

def match_id(row):
    key = "|".join(str(row.get(c, '')) for c in MATCH_ID_COLUMNS)
    return hashlib.sha1(key.encode('utf-8')).hexdigest()[:16]


def a_is_winner(mid, seed=ORIENTATION_SEED):
    """Feste, reihenfolgeunabhängige A/B-Zuordnung pro Match."""
    return hashlib.sha1(f"{seed}:{mid}".encode('utf-8')).digest()[0] % 2 == 0


def remove_margin(odds_a, odds_b):
    """
    Wahrscheinlichkeit für A aus zwei Quoten, 1/o normiert (Summe beider Seiten = 1). Setzt Außenseiter zu hoch an und
    dient deshalb nur noch als Preis-Proxy (fair_ps), als faire Wahrscheinlichkeit gilt power_fair.
    """
    inv_a, inv_b = 1.0 / np.asarray(odds_a, float), 1.0 / np.asarray(odds_b, float)
    return inv_a / (inv_a + inv_b)


def power_fair(odds_a, odds_b, iters=10):
    """
    Faire Wahrscheinlichkeit für A nach der Power-Methode: (1/o_a)^k + (1/o_b)^k = 1, p = (1/o_a)^k, Newton ab k = 1.
    1/o normiert (remove_margin) setzt den Außenseiter zu hoch an, weil er dann kaum Marge trägt, Messwerte in
    docs/DETAILS.md unter „Sharp vs. Rest“ und „Marge in den Backtests“. Auf Betfair-Quoten (nur Back-Preise) bleibt p
    zwischen Bid und Ask. Fehlende Quoten ergeben NaN.
    """
    log_a, log_b = np.log(1 / np.asarray(odds_a, float)), np.log(1 / np.asarray(odds_b, float))
    k = np.ones_like(log_a)
    for _ in range(iters):
        p_a, p_b = np.exp(k * log_a), np.exp(k * log_b)
        k = k - (p_a + p_b - 1) / (log_a * p_a + log_b * p_b)
    return np.exp(k * log_a)


def _valid_odds(a, b):
    return np.isfinite(a) & np.isfinite(b) & (a > 1.0) & (b > 1.0)


def prepare_matches(df, seed=ORIENTATION_SEED, with_elo=True, elo2_params=None, columns=None):
    """
    Rohdaten (Schema data/matches.csv) -> Matches in A/B-Sicht, chronologisch sortiert.
    Behält alle Originalspalten (columns=None) und ergänzt:
    match_id, date, year, tour, player_a, player_b, label (1 = A gewinnt), status,
    rank_a/b, elo_a/b, elo2_* (siehe elo.elo2_features), <book>_a/<book>_b für b365, ps, avg, max, bfe,
    market_source, p_market_fair (faire Wahrscheinlichkeit aus der Quelle laut MARKET_SOURCES, Power-Methode), market_from
    (ab wann dieser Preis bekannt ist, market_release) und fair_ps.
    columns: nur diese Originalspalten behalten (z.B. MODEL_COLUMNS für Backtest und Training); die übrigen werden gar
    nicht erst kopiert, Rohquoten und Elo-Zwischenspalten fallen am Ende weg. Die ergänzten Spalten sind dieselben.
    """
    if columns is not None:
        wanted = set(columns) | set(PREPARE_COLUMNS)
        df = df[[c for c in df.columns if c in wanted]]
    df = df.dropna(subset=['winner_name', 'loser_name', 'tourney_date']).copy()
    if 'match_num' not in df.columns:
        df['match_num'] = range(len(df))
    df['match_num'] = pd.to_numeric(df['match_num'], errors='coerce').fillna(0)
    for col in ('winner_rank', 'loser_rank'):
        df[col] = pd.to_numeric(df.get(col), errors='coerce').fillna(MISSING_RANK)
    if with_elo:
        df = compute_elo_ratings(df)  # Stand VOR dem Match, pro Tour, in echter Reihenfolge
        df = df.join(elo2_features(df, elo2_params))
    else:
        df = chronological(df).reset_index(drop=True)

    # Echtes Matchdatum, sonst Turnierstart (Sackmann kennt nur den)
    df['date'] = match_dates(df)
    df = df[df['date'].notna()].copy()
    df['year'] = df['date'].dt.year
    df['tour'] = df['tour'].fillna('atp') if 'tour' in df.columns else 'atp'
    df['level'] = df['level'].fillna('main').replace('', 'main') if 'level' in df.columns else 'main'
    df['status'] = match_status(df)

    df['match_id'] = [match_id(r) for r in records(df, MATCH_ID_COLUMNS)]
    a_win = np.array([a_is_winner(m, seed) for m in df['match_id']])
    df['label'] = a_win.astype(int)
    df['player_a'] = np.where(a_win, df['winner_name'], df['loser_name'])
    df['player_b'] = np.where(a_win, df['loser_name'], df['winner_name'])
    df['rank_a'] = np.where(a_win, df['winner_rank'], df['loser_rank'])
    df['rank_b'] = np.where(a_win, df['loser_rank'], df['winner_rank'])
    if 'winner_elo' in df.columns:
        df['elo_a'] = np.where(a_win, df['winner_elo'], df['loser_elo'])
        df['elo_b'] = np.where(a_win, df['loser_elo'], df['winner_elo'])
    if 'winner_elo2' in df.columns:
        for col in ('elo2', 'elo2_surf', 'elo2_mix', 'elo2_n'):
            df[f'{col}_a'] = np.where(a_win, df[f'winner_{col}'], df[f'loser_{col}'])
            df[f'{col}_b'] = np.where(a_win, df[f'loser_{col}'], df[f'winner_{col}'])
        df['elo2_prob_a'] = np.where(a_win, df['elo2_p_winner'], 1 - df['elo2_p_winner'])
    for book, (w, l) in BOOKS.items():
        missing = pd.Series(np.nan, index=df.index)
        ow = pd.to_numeric(df[w] if w in df.columns else missing, errors='coerce').to_numpy(float)
        ol = pd.to_numeric(df[l] if l in df.columns else missing, errors='coerce').to_numpy(float)
        ok = _valid_odds(ow, ol)
        ow, ol = np.where(ok, ow, np.nan), np.where(ok, ol, np.nan)
        df[f'{book}_a'] = np.where(a_win, ow, ol)
        df[f'{book}_b'] = np.where(a_win, ol, ow)

    df['p_market_fair'], df['market_source'] = market_probability(df)
    df['market_from'] = market_release(df)
    # Pinnacle ohne Marge (nur PS, ohne Fallback) als Preis-Proxy für Exchange/PM-Venues. Bewusst proportional: Kalshi und
    # Polymarket bewerten Außenseiter höher als jede faire Pinnacle-Schätzung, proportional liegt dort näher am echten
    # Preis (Kalshi Closing ab Quote 4,25, Median +3,6 / +5,0 / -1,2 % gegen -3,5 / -10,3 / -28,5 % mit Power, docs/DETAILS.md).
    df['fair_ps'] = remove_margin(df['ps_a'], df['ps_b'])
    if columns is not None:
        keep = set(columns)
        df = df.drop(columns=[c for c in df.columns
                              if c not in keep and c in _INTERMEDIATE])
    return chronological(df).reset_index(drop=True)


def match_status(df):
    """Status je Match ('completed', 'RET', 'DEF', 'W/O', ...): fehlend = 'completed', W/O auch aus dem Spielstand."""
    status = df['status'] if 'status' in df.columns else pd.Series('completed', index=df.index)
    status = status.fillna('completed').astype(str)
    if 'score' in df.columns:
        status = status.mask(df['score'].astype(str).str.contains('W/O', na=False), 'W/O')
    return status


def market_release(df):
    """
    Tag, ab dem der Schlusskurs eines Matches bekannt ist: der Montag nach dem letzten bepreisten Match des Turniers, weil
    tennis-data erst nach Turnierende veröffentlicht (#49). Bei Grand Slams frühestens der Montag nach 13 Tagen ab
    Turnierstart, falls ein Teil des Turniers unter einer anderen Kennung steht. Ohne Preis NaT.
    Das Turnierende legt nur fest, WANN ein Preis freigegeben wird; an diesem Tag ist es bekannt.
    """
    priced = df['p_market_fair'].notna()
    keys = [df[c].astype(str) for c in ('tour', 'tourney_id', 'tourney_name', 'tourney_date') if c in df.columns]
    last = df['date'].where(priced).groupby(keys).transform('max')
    if 'tourney_level' in df.columns:
        start = pd.to_datetime(df['tourney_date'].astype(str).str[:8], format='%Y%m%d', errors='coerce')
        last = last.mask(df['tourney_level'].eq('G') & (start + pd.Timedelta(days=13) > last), start + pd.Timedelta(days=13))
    monday = last + pd.to_timedelta(7 - last.dt.day_of_week, unit='D')
    return monday.where(priced)


def market_probability(df, sources=MARKET_SOURCES):
    """Faire Markt-Wahrscheinlichkeit für A (Power-Methode) aus der ersten Quelle mit gültigen Quoten -> (p, Quelle)."""
    p = np.full(len(df), np.nan)
    source = np.full(len(df), 'none', dtype=object)
    for book in sources:
        if f'{book}_a' not in df.columns:
            continue
        fair = power_fair(df[f'{book}_a'], df[f'{book}_b'])
        take = np.isnan(p) & np.isfinite(fair)
        p[take], source[take] = fair[take], book
    return p, source


# ----------------------------------------------------------------- Hilfen

def logit(p, eps=1e-6):
    p = np.clip(np.asarray(p, float), eps, 1 - eps)
    return np.log(p / (1 - p))


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.asarray(x, float)))


def fit_logistic(X, y, l2=1e-4, iters=50, *, offset=0.0):
    """Newton-Verfahren ohne automatischen Intercept. Optionaler fester Logit je Zeile (#137)."""
    X, y = np.asarray(X, float), np.asarray(y, float)
    if X.ndim == 1:
        X = X[:, None]
    w = np.zeros(X.shape[1])
    for _ in range(iters):
        p = sigmoid(offset + X @ w)
        grad = X.T @ (p - y) + l2 * w
        hess = (X * (p * (1 - p))[:, None]).T @ X + l2 * np.eye(X.shape[1])
        step = np.linalg.solve(hess, grad)
        w -= step
        if np.max(np.abs(step)) < 1e-8:
            break
    return w


def tour_of(matches):
    """
    Die eine Tour der Matches ('atp', 'wta'); None ohne Spalte 'tour' oder ohne Zeilen. Mehrere Touren -> ValueError:
    Backtest, Experiment und Live-Training laufen je Tour, und das Standard-gbdt hängt an der Tour (DEFAULT_GROUPS).
    """
    if 'tour' not in matches.columns:
        return None
    tours = pd.Series(matches['tour']).dropna().unique()
    if len(tours) > 1:
        raise ValueError(f"Matches aus mehreren Touren ({', '.join(map(str, tours))}): gbdt läuft je Tour")
    return str(tours[0]) if len(tours) else None


def playable(df):
    """Gespielte Matches (W/O hat kein Ergebnis, aus dem man lernen kann)."""
    return df['status'] != 'W/O'


class Predictor:
    name = "base"

    def __init__(self):
        self.fit_max_date = None

    def fit(self, history):
        self.fit_max_date = history['date'].max() if len(history) else None

    def predict(self, window):
        raise NotImplementedError

    def _check_no_leakage(self, window):
        if self.fit_max_date is not None and len(window):
            assert self.fit_max_date < window['date'].min(), \
                f"{self.name}: Fit-Daten bis {self.fit_max_date} überschneiden Testfenster ab {window['date'].min()}"


class MarketPredictor(Predictor):
    """Markt ohne Marge: Pinnacle -> Betfair Exchange -> Durchschnittsquote (Quelle in market_source)."""
    name = "market"

    def predict(self, window):
        return market_probability(window)[0]


class RankPredictor(Predictor):
    """Logistisch auf log(Rang B) - log(Rang A), walk-forward gefittet."""
    name = "rank"
    min_train = 100

    def __init__(self):
        super().__init__()
        self.coef = 0.5  # vernünftiger Startwert, bis genug Historie da ist

    @staticmethod
    def feature(df):
        return np.log(df['rank_b'].to_numpy(float) + 1) - np.log(df['rank_a'].to_numpy(float) + 1)

    def fit(self, history):
        super().fit(history)
        h = history[playable(history)]
        if len(h) >= self.min_train:
            self.coef = fit_logistic(self.feature(h), h['label'])[0]

    def predict(self, window):
        self._check_no_leakage(window)
        return sigmoid(self.coef * self.feature(window))


class EloPredictor(Predictor):
    """Elo aus src/elo.py (K = 32, pro Tour, Aufgaben mit halbem K), Stand vor dem Match. Braucht keinen Fit."""
    name = "elo"

    def predict(self, window):
        return 1.0 / (1.0 + 10 ** ((window['elo_b'].to_numpy(float) - window['elo_a'].to_numpy(float)) / 400))


class Elo2Predictor(Predictor):
    """
    Elo2 aus src/elo.py (K im 538-Stil, Mix aus Gesamt- und Untergrund-Elo, Parameter pro Tour aus
    elo.ELO2_PARAMS, gewählt nur auf Daten vor 2020). Stand vor dem Match, braucht keinen Fit.
    """
    name = "elo2"

    def predict(self, window):
        return window['elo2_prob_a'].to_numpy(float)


class BlendPredictor(Predictor):
    """
    Logistische Regression auf logit(p_market) + logit(p_model), walk-forward gefittet
    auf den out-of-sample-Vorhersagen früherer Fenster. Das ist der Go/No-Go-Test:
    bekommt das Modell kein Gewicht, verbessert es den Markt nicht.
    Solange zu wenig Historie da ist, gilt p = p_market (Gewichte 1, 0).
    """
    min_train = 300

    def __init__(self, base, name=None):
        super().__init__()
        self.base = base
        self.name = name or f"blend_{base}"
        self.coef = np.array([1.0, 0.0])
        self.n_train = 0

    def _features(self, df):
        return np.column_stack([logit(df['p_market']), logit(df[f'p_{self.base}'])])

    def fit(self, history):
        super().fit(history)
        cols = ['p_market', f'p_{self.base}']
        if not set(cols) <= set(history.columns):
            return
        h = history[playable(history) & history[cols].notna().all(axis=1)]
        self.n_train = len(h)
        if len(h) >= self.min_train:
            self.coef = fit_logistic(self._features(h), h['label'])

    def predict(self, window):
        self._check_no_leakage(window)
        p = sigmoid(self._features(window) @ self.coef)
        return np.where(window[['p_market', f'p_{self.base}']].notna().all(axis=1), p, np.nan)


BASE_PREDICTORS = {'market': MarketPredictor, 'rank': RankPredictor, 'elo': EloPredictor, 'elo2': Elo2Predictor}


STACK_BASES = ('elo2', 'gbdt')


def _stack(n, names):
    """'stack' (elo2 + gbdt), 'stack_bands' (mit Quotenbereichen) oder explizit 'stack_<m1>+<m2>'."""
    from ..models.stack import DEFAULT_BANDS, StackPredictor
    rest = n[len('stack'):].lstrip('_')
    flags = set(rest.split('_')) if rest else set()
    if '+' in rest:
        bases = [b for b in rest.split('+') if b]
    else:
        bases = [b for b in STACK_BASES if b in names]
        if not flags <= {'bands'}:
            raise ValueError(f"Unbekanntes Stacking {n!r} (stack, stack_bands, stack_<m1>+<m2>)")
    if not bases:
        raise ValueError(f"{n} braucht mindestens ein Basismodell (z.B. elo2, gbdt) in --models")
    return StackPredictor(bases, bands=DEFAULT_BANDS if 'bands' in flags else None, name=n)


def make_predictors(names, gbdt_refit='quarter', gbdt_overrides=None, tour=None):
    """
    'market,rank,elo,elo2,gbdt,blend,stack' -> Predictor-Objekte in Rechenreihenfolge.
    'blend' nimmt Elo, 'blend_<modell>' wählt explizit.
    'stack*' siehe _stack. Der Markt wird für Blend, Stack und die Vergleiche immer mitgerechnet.
    'gbdt.<gruppe>:<key>=<wert>' ist eine gbdt-Variante (models/gbdt.py), alle gbdt-Modelle teilen eine Tabelle.
    gbdt_overrides: Einstellungen für alle gbdt-Varianten, nicht für 'gbdt' selbst.
    tour: Tour der Matches (tour_of); legt die Standardgruppen von 'gbdt' und den Varianten fest
    (feature_groups.DEFAULT_GROUPS). Ohne Tour rechnen die gbdt-Modelle ohne Standardgruppen.
    """
    names = [n.strip() for n in names if n.strip()]
    if 'market' not in names:
        names = ['market'] + names
    base, combos = [], []
    shared = None
    for n in names:
        if n == 'blend':
            combos.append(BlendPredictor('elo', name='blend'))
        elif n.startswith('blend_'):
            combos.append(BlendPredictor(n[len('blend_'):], name=n))
        elif n.startswith('stack'):
            combos.append(_stack(n, names))
        elif n.split('.')[0].split(':')[0] == 'gbdt':
            from ..models.gbdt import SharedTable, make_gbdt
            shared = shared or SharedTable()
            base.append(make_gbdt(n, refit=gbdt_refit, shared=shared, overrides=gbdt_overrides, tour=tour))
        elif n in BASE_PREDICTORS:
            base.append(BASE_PREDICTORS[n]())
        else:
            raise ValueError(f"Unbekanntes Modell: {n} (bekannt: {', '.join(BASE_PREDICTORS)}, gbdt, "
                             f"gbdt.<gruppe>:<key>=<wert>, blend, blend_<modell>, stack, stack_bands)")
    known = {p.name for p in base}
    for c in combos:
        needed = [c.base] if isinstance(c, BlendPredictor) else list(c.bases)
        missing = [m for m in needed if m not in known]
        if missing:
            raise ValueError(f"{c.name} braucht die Modelle {', '.join(missing)} in --models")
    return base + combos
