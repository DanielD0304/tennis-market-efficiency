"""
Live-Vorhersagen für anstehende Matches.

Baut für alle Spieler den Stand bis heute auf (Elo, Elo2, H2H, Feature-Stand wie in features.feature_table) und
lässt das Live-Modell für ein beliebiges Paar (Spieler A, Spieler B, Untergrund) die Siegwahrscheinlichkeit schätzen.

Datenbasis ist data/matches.csv (siehe src/update_data.py): Sackmann mit Aufschlag-Stats,
danach tennis-data.co.uk und ESPN (jedes beendete Match, auch im laufenden Turnier, ohne Stats).
Die Daten werden beim Start automatisch aktualisiert, wenn sie älter als 24 Stunden sind.

Bei gbdt und elo2 landet der aufgebaute Zustand (Elo, Elo2, H2H, Matches, Feature-Stand) in
data/cache/predictor_<modell>.pkl und wird wiederverwendet, solange data/matches.csv (Pfad, Änderungszeit, Größe),
config.data_years_start und der Code, der ihn baut (STATE_SOURCES), unverändert sind: neu gerechnet wird also einmal
nach jedem Daten-Update. Die Modelle selbst (models/gbdt_<tour>.pkl) werden jedes Mal frisch geladen.

Der Untergrund wird, wenn nicht angegeben, aus dem Turniernamen bestimmt (build._tourney_lookup),
sonst aus dem Turnier, das beide Spieler gerade spielen. Ein expliziter Untergrund hat Vorrang.

Feature-Gruppen (#47): Der Feature-Stand führt die Gruppen aus feature_groups.live_groups() mit (Vereinigung der
Standardgruppen aller Touren, DEFAULT_GROUPS), jedes gbdt-Modell liest daraus die Spalten seiner Tour. Ein Live-Modell,
dessen Spalten nicht zu den Standardgruppen seiner Tour passen (z.B. trainiert vor #47), wird beim Laden abgelehnt.
Die Live-Zeile gleicht der Zeile aus models.gbdt.gbdt_table (tests/test_predict.py), mit den bekannten Lücken: indoor
ist live immer 0 (#74, kein Court in der Abfrage). W/O-Zeilen fehlen in Elo, H2H und Interface wie im Training, nur die
Gruppe activity merkt sich, wer das Match abgegeben hat (#48).

Historie (#68): Der Stand läuft ab feature_groups.live_history() (Standard 2005, vor update_data.FIRST_YEAR aus
data/matches_from<jahr>.csv, history.load_long), wie das Live-Modell, das ab config.data_years_start trainiert ist und
diese Vorgeschichte kennt. Ein Modell mit anderer Historie wird beim Laden abgelehnt.

Turnier (#51, #54): Die Gruppen context und speed lesen Turnier, Kategorie und Runde. predict() sucht zum Turniernamen
die letzte Austragung in den Daten (sonst das laufende Turnier der Spieler); liegt sie höchstens CURRENT_TOURNEY_DAYS
zurück, ist es dieselbe Austragung (Turnierverlauf zählt), sonst eine neue mit den Angaben der alten. Ohne angegebene
Runde gilt die Runde nach dem letzten Sieg der Spieler in dieser Austragung, sonst bleibt sie leer.

Namen (#124): Gleicher Name auf ATP und WTA bekommt auf der WTA den Zusatz ' (WTA)'. resolve() und predict() nehmen
die Tour, wenn der Aufrufer sie kennt. Ohne Tour entscheidet bei predict() (resolve_pair) zuerst die Tour des Gegners,
sonst der Namensvetter mit dem jüngsten Match; bei gleichem Datum bleibt der Name unaufgelöst.

Welches Modell rechnet, ist konfigurierbar (config.live_model oder MatchPredictor(model=...)):
    gbdt         LightGBM (models/gbdt_<tour>.pkl, erzeugt mit python -m src.models.gbdt --tour atp)
    elo2         Elo2 (src/elo.py), braucht kein trainiertes Modell
Gewählt wird das Modell, das im Walk-forward-Backtest am besten abschneidet (siehe PR und docs/DETAILS.md).

Nutzung:
    from src.predict import MatchPredictor
    p = MatchPredictor()
    p.predict("Medvedev D.", "Struff J.L.", surface="Hard")
    p.predict("Medvedev D.", "Struff J.L.", tournament="Rolex Shanghai Masters")
    p.predict_proba({'player_a': "Medvedev D.", 'player_b': "Struff J.L.", 'surface': "Hard"})
"""

import os
import re
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date
from difflib import get_close_matches
from functools import lru_cache
from itertools import repeat

import pandas as pd

from . import cache
from . import data_loader as dl
from .chronology import match_dates
from .config import default_config
from .elo import Elo2, _best_of, _surface, compute_elo_ratings
from .feature_groups import STAT_COLUMNS, default_gaps, default_groups, group_columns, live_groups, live_history
from .matchup import tourney_key
from .names import candidate_keys, player_key
from .features import is_walkover
from .sources.build import GRAND_SLAMS, VALID_SURFACES, _tourney_lookup
from .sources.places import tourney_country

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Unter so vielen Matches in der Historie ist die Vorhersage kaum belastbar
MIN_HISTORY = 5
# Ohne Turniernamen: das letzte Turnier beider Spieler zählt, wenn es höchstens so lange her ist
CURRENT_TOURNEY_DAYS = 10
DEFAULT_SURFACE = 'Hard'
LIVE_MODELS = ('gbdt', 'elo2')
# Zusatz für WTA-Spielerinnen, deren Name auch auf der ATP vorkommt (_build_history, resolve, #124)
WTA_SUFFIX = " (WTA)"

# Spalten, die der Durchlauf in _build_history liest (liest er ein neues Feld, gehört es hierher).
# Aufschlag-Stats (STAT_COLUMNS) und best_of für die Feature-Gruppen (feature_groups.GROUP_INPUT_COLUMNS, #47)
ROW_COLUMNS = tuple(dict.fromkeys(
    ('winner_name', 'loser_name', 'status', 'score', 'tour', 'surface', 'tourney_level', 'tourney_name', 'round',
     'played_on', 'minutes', 'best_of', 'winner_rank', 'loser_rank', 'w_svpt', 'winner_elo_after', 'loser_elo_after',
     'tourney_id', 'tourney_level', 'level', 'tourney_ioc', 'court')
    + tuple(f'{side}_{k}' for side in ('winner', 'loser') for k in ('dob', 'hand', 'ioc')) + tuple(STAT_COLUMNS)))
# Was im Cache landet, und der Code, von dem es abhängt: ändert sich eine dieser Dateien, wird neu gebaut
STATE = ('h2h', 'players', '_index', 'matches', 'ranks', 'elo', 'tour', 'meta', 'elo2', 'features',
         'last_match_date', '_surface_rows', 'editions', '_edition_of')
STATE_SOURCES = ('predict.py', 'elo.py', 'features.py', 'feature_groups.py', 'chronology.py', 'data_loader.py',
                 'names.py', 'score.py', 'evaluation/predictors.py', 'sources/build.py', 'sources/common.py',
                 'activity.py', 'context.py', 'matchup.py', 'player_style.py', 'recovery.py', 'history.py', 'update_data.py')
# Nächste Runde nach einem Sieg (Turnierverlauf live, wenn der Aufrufer die Runde nicht kennt). Nach Q2 (bei 250/500
# und WTA meist die letzte Qualifikationsrunde), Q3 und RR (danach RR oder SF) ist die Runde offen, dann bleibt sie leer
# wie bei Quellen ohne Runde
NEXT_ROUND = {'R128': 'R64', 'R64': 'R32', 'R32': 'R16', 'R16': 'QF', 'QF': 'SF', 'SF': 'F', 'Q1': 'Q2'}


@dataclass
class Prediction:
    player_a: str
    player_b: str
    prob_a: float
    prob_b: float
    n_matches_a: int
    n_matches_b: int
    warnings: list = field(default_factory=list)
    surface: str = DEFAULT_SURFACE
    surface_source: str = 'default'  # manual, tournament, current oder default
    model: str = 'gbdt'


class MatchPredictor:
    def __init__(self, config=default_config, matches=None, model=None, gbdt_dir=None, use_cache=True, read_only=False):
        """
        matches: DataFrame im Schema von data/matches.csv (für Tests, ohne Cache). Standard: dl.load_matches()
        ab config.data_years_start, damit ELO dieselbe Basis hat wie im Training; der Zustand dazu kommt aus
        data/cache/, solange Daten und Code gleich sind (use_cache=False: immer neu aufbauen, nichts speichern).
        model: 'gbdt' oder 'elo2' (Standard: config.live_model).
        gbdt_dir: Ordner mit gbdt_<tour>.pkl (Standard: models/).
        """
        self.config = config
        self.model_name = model or config.live_model
        if self.model_name not in LIVE_MODELS:
            raise ValueError(f"Unbekanntes Live-Modell {self.model_name!r} (bekannt: {', '.join(LIVE_MODELS)})")

        # Vorgeschichte des Stands (Jahr) zum Abgleich mit dem Modell; None bei übergebenen Matches (Tests)
        self.history = None
        if matches is None:
            self._load_state(use_cache, read_only)
            self.history = live_history() if self.model_name == 'gbdt' else None
        else:
            self._build_history(matches)

        if self.model_name == 'gbdt':
            self._init_gbdt(gbdt_dir or os.path.join(REPO_ROOT, 'models'))

    def _init_gbdt(self, folder):
        """
        LightGBM pro Tour laden (den Feature-Stand bis heute baut _build_history bzw. liefert der Cache). Das Modell muss
        genau die Spalten des Standard-gbdt seiner Tour erwarten (FEATURES + Standardgruppen), sonst ValueError: ein
        Modell von vor #47 bekäme sonst still eine Zeile, die nicht zu seinem Training passt.
        """
        from .models.gbdt import FEATURES, GBDTModel

        self.gbdt = {}
        for tour in sorted(set(self.tour.values())):
            path = os.path.join(folder, f'gbdt_{tour}.pkl')
            hint = f"python -m src.models.gbdt --tour {tour}"
            if not os.path.exists(path):
                raise FileNotFoundError(f"Kein LightGBM-Modell unter {path} ({hint}).")
            model = GBDTModel.load(path)
            groups = default_groups(tour)
            if list(model.features) != FEATURES + group_columns(groups) or (model.groups or ()) != groups:
                have = ', '.join(model.groups) if model.groups else 'keine'
                raise ValueError(f"Das Live-Modell {path} passt nicht zum Standard-gbdt für {tour.upper()}: "
                                 f"trainiert mit Feature-Gruppen {have}, erwartet {', '.join(groups) or 'keine'} "
                                 f"(feature_groups.DEFAULT_GROUPS). Neu trainieren: {hint}")
            if self.history is not None and model.history != self.history:
                raise ValueError(f"Das Live-Modell {path} hat Vorgeschichte ab {model.history or 'unbekannt'}, der "
                                 f"Live-Stand ab {self.history} (feature_groups.DEFAULT_HISTORY). Neu trainieren: {hint}")
            if model.gaps != default_gaps(tour):
                raise ValueError(f"Das Live-Modell {path} ist mit gaps={model.gaps} für fehlende Spielstände trainiert, "
                                 f"der Live-Stand nutzt {default_gaps(tour)} (feature_groups.DEFAULT_GAPS). "
                                 f"Neu trainieren: {hint}")
            extra = self.features.extra
            missing = set(model.features) - set(FEATURES + (extra.columns if extra is not None else []))
            if missing:
                raise ValueError(f"Der Feature-Stand führt die Spalten {sorted(missing)} nicht mit (live_groups)")
            self.gbdt[tour] = model

    # ------------------------------------------------------------------ Daten

    def _load_state(self, use_cache=True, read_only=False):
        """Zustand zu data/matches.csv aus data/cache/predictor_<modell>.pkl oder neu aufbauen (und speichern)."""
        if not read_only:
            dl.refresh_matches()
        name = f"predictor_{self.model_name}"
        from .history import load_long
        from .update_data import FIRST_YEAR, history_paths
        # gbdt: Vorgeschichte wie das Live-Modell (DEFAULT_HISTORY); elo2 bleibt beim gemessenen Stand ab data_years_start
        first = live_history() if self.model_name == 'gbdt' else self.config.data_years_start
        long_path = history_paths(first)[0] if self.model_name == 'gbdt' and first < FIRST_YEAR else None
        key = {'matches': cache.file_stamp(dl.MATCHES_PATH), 'first_year': first,
               'long': cache.file_stamp(long_path) if long_path and os.path.exists(long_path) else None,
               'split': FIRST_YEAR, 'code': cache.code_hash(STATE_SOURCES), 'versions': (sys.version, pd.__version__)}
        state = cache.load(name, key) if use_cache else None
        if state is not None:
            self._restore(state)
            print(f"Predictor ({self.model_name}): Stand bis {self.last_match_date:%Y-%m-%d} aus dem Cache")
            return
        if long_path is None:
            df = dl.load_matches(first_year=first, refresh=False)
        else:
            # je Tour wie im Training (models.gbdt.main): load_long gleicht die Namen der langen Historie je Tour ab
            df = pd.concat([load_long(first, None, t, refresh=False) for t in ('atp', 'wta')], ignore_index=True)
        self._build_history(df)
        if use_cache and not read_only:
            cache.save(name, key, {k: getattr(self, k) for k in STATE})

    def _restore(self, state):
        for k in STATE:
            setattr(self, k, state[k])
        self._surface_lookup = _tourney_lookup(self._surface_rows, 'surface', VALID_SURFACES, None)

    def _build_history(self, df):
        """
        Stand aller Spieler nach dem letzten Match, in einem Durchlauf in echter Reihenfolge: H2H, Matches fürs
        Interface, Ranking, Metadaten, Elo (vorher einmal pro Tour gerechnet) und Elo2, dazu beim Modell 'gbdt' der
        LightGBM-Feature-Stand (features).
        """
        from .evaluation.predictors import match_status
        from .features import FeatureBuilder

        df = df.dropna(subset=['winner_name', 'loser_name', 'tourney_date'])
        df = dl.enforce_schema(df.copy())
        if 'match_num' not in df.columns:
            df['match_num'] = range(len(df))
        df = compute_elo_ratings(df)  # pro Tour, in echter Reihenfolge (die behält df ab hier)
        # Echtes Matchdatum (sonst Turnierstart)
        df['match_date_obj'] = match_dates(df)
        df = df.dropna(subset=['match_date_obj'])
        df['played_on'] = df['match_date_obj']
        # Gleicher Name auf ATP und WTA: die WTA-Spielerin bekommt einen Zusatz, Historien bleiben getrennt
        tours_of = defaultdict(set)
        for tour, w, l in zip(df['tour'], df['winner_name'], df['loser_name']):
            tours_of[w].add(tour)
            tours_of[l].add(tour)
        clash = {n for n, t in tours_of.items() if len(t) > 1}
        if clash:
            wta = df['tour'] == 'wta'
            for col in ('winner_name', 'loser_name'):
                df.loc[wta & df[col].isin(clash), col] = df.loc[wta & df[col].isin(clash), col] + WTA_SUFFIX

        rows = df[['tourney_name', 'tourney_date', 'surface']].astype(str)
        if 'location' in df.columns:
            rows['location'] = [_text(loc) for loc in df['location']]
        # Gleiche Zeilen nur einmal, jeweils die letzte (der Lookup nimmt den neuesten Eintrag): gleiches Ergebnis
        self._surface_rows = rows.drop_duplicates(keep='last').to_dict('records')
        self._surface_lookup = _tourney_lookup(self._surface_rows, 'surface', VALID_SURFACES, None)

        self.h2h = {}
        self.players = {}  # player_key -> Name wie in den Daten
        self._index = defaultdict(set)  # alle Kandidaten-Schlüssel -> Namen
        self.matches = defaultdict(list)  # Name -> Match-Zusammenfassungen fürs Interface
        self.ranks = {}
        self.elo = {}
        self.tour = {}  # Name -> 'atp'/'wta'
        self.meta = {}  # Name -> {'dob', 'hand', 'ioc'} (neuester Stand)
        self.elo2 = Elo2()  # Stand nach dem letzten Match, für predict_proba
        self.editions = {}     # (Tour, tourney_id) -> Angaben der Austragung und letztes Matchdatum
        self._edition_of = {}  # (Tour, tourney_key(Name)) -> {Level: (Tour, tourney_id) der letzten Austragung}
        # Ein Stand für alle Touren mit den Gruppen aller Touren; jedes Modell liest seine Spalten (siehe _init_gbdt)
        self.features = FeatureBuilder(live_groups()) if self.model_name == 'gbdt' else None
        extra = self.features.extra if self.features is not None else None
        if extra is not None and {'market', 'marketlag'} & set(extra.groups):
            # p_market_fair (faire Schlussquote) gibt es in diesem Durchlauf nicht; erst nachziehen, dann freischalten
            raise NotImplementedError("Die Gruppen market und marketlag laufen live noch nicht (p_market_fair fehlt in _build_history)")
        keys = {}  # Name -> player_key; die Kandidaten-Schlüssel stehen dann schon im Index

        statuses = match_status(df) if self.features is not None else repeat(None)
        for row, status in zip(dl.records(df, ROW_COLUMNS), statuses):
            if is_walkover(row):
                # W/O: kein gespieltes Match; nur activity merkt sich, wer es abgegeben hat (FeatureBuilder.update)
                if self.features is not None:
                    self.features.update({'tour': row.get('tour'), 'player_a': row['winner_name'],
                                          'player_b': row['loser_name'], 'label': 1, 'date': row['played_on'],
                                          'score': row.get('score'), 'status': status})
                continue
            winner, loser = row['winner_name'], row['loser_name']

            h2h_key = tuple(sorted((winner, loser)))
            if h2h_key not in self.h2h:
                self.h2h[h2h_key] = {'p1': h2h_key[0], 'wins1': 0, 'wins2': 0}

            entry = self.h2h[h2h_key]
            if winner == entry['p1']:
                entry['wins1'] += 1
            else:
                entry['wins2'] += 1

            for name in (winner, loser):
                if name not in keys:
                    keys[name] = player_key(name)
                    # Schlüssel ohne ' (WTA)': eine Kurzform findet beide Namensvettern, resolve trennt nach Tour (#124)
                    for k in candidate_keys(_base(name), reverse=False):
                        self._index[k].add(name)
                if keys[name]:
                    self.players[keys[name]] = name

            score = _text(row.get('score'))
            tour = _text(row.get('tour')) or 'atp'
            tid = _text(row.get('tourney_id'))
            # wie prepare_matches: fehlendes Level ist die Haupttour
            level = _text(row.get('level')) or 'main'
            if tid:
                name = _text(row.get('tourney_name'))
                done = self.editions.get((tour, tid), {}).get('final', False)
                self.editions[(tour, tid)] = {
                    'tourney_id': tid, 'tourney_name': name, 'tourney_level': _text(row.get('tourney_level')),
                    'level': level, 'tourney_ioc': _text(row.get('tourney_ioc')), 'court': _text(row.get('court')),
                    'last': row['played_on'].date(), 'final': done or _text(row.get('round')).upper() == 'F'}
                if tourney_key(name):
                    self._edition_of.setdefault((tour, tourney_key(name)), {})[level] = (tour, tid)
            for name, side in ((winner, 'winner'), (loser, 'loser')):
                self.tour[name] = tour
                meta = {k: _text(row.get(f'{side}_{k}')) for k in ('dob', 'hand', 'ioc')}
                self.meta[name] = {k: v or self.meta.get(name, {}).get(k, '') for k, v in meta.items()}

            day = row['played_on'].date()
            for name, opp, won, rank in ((winner, loser, True, row['winner_rank']),
                                         (loser, winner, False, row['loser_rank'])):
                self.matches[name].append({
                    'date': day, 'opponent': opp, 'won': won,
                    'surface': row['surface'], 'tournament': _text(row.get('tourney_name')),
                    'round': _text(row.get('round')), 'score': score if won else _flip_score(score),
                    'tourney_id': tid,
                    'has_stats': row['w_svpt'] > 0,
                })
                if rank < 9999:
                    self.ranks[name] = int(rank)

            # ELO nach dem Match
            self.elo[winner] = row['winner_elo_after']
            self.elo[loser] = row['loser_elo_after']
            m = None
            if self.features is not None:
                # wie feature_table(prepare_matches(...)): für den Stand ist egal, wer Spieler A ist (A = Sieger)
                m = {'tour': row.get('tour'), 'player_a': winner, 'player_b': loser, 'label': 1,
                     'date': row['played_on'], 'surface': row.get('surface'), 'score': row.get('score'),
                     'status': status, 'minutes': row.get('minutes'), 'best_of': row.get('best_of'),
                     # Turnier und Runde für context und speed (#51, #54), wie in prepare_matches
                     'tourney_id': row.get('tourney_id'), 'tourney_name': row.get('tourney_name'),
                     'tourney_level': row.get('tourney_level'), 'level': level, 'round': row.get('round'),
                     'tourney_ioc': row.get('tourney_ioc'), 'court': row.get('court'),
                     'winner_hand': row.get('winner_hand'), 'loser_hand': row.get('loser_hand')}
                if extra is not None:
                    # Spalten der Gruppen (GROUP_INPUT_COLUMNS): Stats wie in den Daten (w_/l_ = Sieger/Verlierer),
                    # Elo2 VOR dem Match aus Sicht des Siegers wie elo.elo2_features und prepare_matches
                    m.update({c: row.get(c) for c in STAT_COLUMNS})
                    elo_tour = row.get('tour') if isinstance(row.get('tour'), str) else 'atp'  # wie Elo2.observe
                    surf = _surface(row)
                    m['elo2_mix_a'] = self.elo2.rating(elo_tour, winner, surf)[2]
                    m['elo2_mix_b'] = self.elo2.rating(elo_tour, loser, surf)[2]
                    m['elo2_prob_a'] = self.elo2.prob(elo_tour, winner, loser, surf, _best_of(row))
            self.elo2.observe(row)
            if m is not None:
                self.features.update(m)

        self.last_match_date = df['played_on'].max()

    def _candidates(self, name, tour=None):
        """
        Namen in den Daten, die mit name gemeint sein können (#124), nur auf der Tour tour, wenn angegeben. Mehr als ein
        Name nur bei Namensvettern über die Touren ('X' auf der ATP, 'X (WTA)'); sonst höchstens einer wie bisher.
        Ein ausdrückliches ' (WTA)' legt die WTA fest (mit tour='atp' gibt es dann keinen Kandidaten).
        """
        if not isinstance(name, str):
            return set()
        if name.endswith(WTA_SUFFIX):
            if tour not in (None, 'wta'):
                return set()
            if name in self.matches:
                return {name}
            name, tour = _base(name), 'wta'

        def on_tour(n):
            return tour is None or self.tour.get(n) == tour

        def one_player(names):
            # ein Spieler oder Namensvettern über die Touren (gleicher Name ohne Zusatz)
            return bool(names) and len({_base(n) for n in names}) == 1

        # Einen bekannten vollen Namen nie durch einen anderen mit gleicher Initiale ersetzen.
        exact = {n for n in (name, name + WTA_SUFFIX) if n in self.matches}
        if exact:
            return {n for n in exact if on_tour(n)}
        keys = candidate_keys(name)
        for key in keys:
            names = {n for n in self._index.get(key, ()) if on_tour(n)}
            if one_player(names):
                return names
        if keys and not keys[0][1]:
            # Ohne Initial: nur Nachname, wenn eindeutig
            same_surname = {n for k, ns in self._index.items() if k[0] == keys[0][0] for n in ns if on_tour(n)}
            if one_player(same_surname):
                return same_surname
        return set()

    def _last_day(self, name):
        matches = self.matches.get(name)
        return matches[-1]['date'] if matches else date.min

    def _pick(self, names):
        """Einer der Kandidaten: bei Namensvettern der mit dem jüngsten Match, bei Gleichstand keiner (None)."""
        if len(names) <= 1:
            return next(iter(names), None)
        last = {n: self._last_day(n) for n in names}
        newest = max(last.values())
        top = [n for n, d in last.items() if d == newest]
        return top[0] if len(top) == 1 else None

    def resolve(self, name, tour=None):
        """
        Name in beliebigem Format (Bookie, Kurzform) -> Name in den Daten, oder None (z.B. Doppel, unbekannt).
        tour ('atp'/'wta'), wenn der Aufrufer sie kennt: nur Spieler dieser Tour. Ohne Tour gewinnt bei Namensvettern
        über die Touren der mit dem jüngsten Match, bei gleichem Datum gibt es None (#124).
        """
        return self._pick(self._candidates(name, tour))

    def resolve_pair(self, player_a, player_b, tour=None):
        """
        Beide Namen eines Matches auflösen -> (Name A, Name B), None für einen unbekannten Spieler. Ohne Tour entscheidet
        bei Namensvettern zuerst die Tour des Gegners: gibt es genau eine Tour, auf der beide spielen, gilt diese. Spielen
        beide auf mehreren gemeinsamen Touren, gilt die mit dem jüngeren älteren der beiden letzten Matches, bei
        Gleichstand keine (None, None). Ohne gemeinsame Tour wird jeder Name für sich aufgelöst (wie resolve).
        """
        ca, cb = self._candidates(player_a, tour), self._candidates(player_b, tour)
        if not ca or not cb or tour is not None:
            return self._pick(ca), self._pick(cb)
        options = []
        for t in {self.tour.get(n) for n in ca} & {self.tour.get(n) for n in cb}:
            a = self._pick({n for n in ca if self.tour.get(n) == t})
            b = self._pick({n for n in cb if self.tour.get(n) == t})
            if a is not None and b is not None and a != b:
                options.append((min(self._last_day(a), self._last_day(b)), a, b))
        if not options:
            return self._pick(ca), self._pick(cb)
        newest = max(o[0] for o in options)
        top = [o for o in options if o[0] == newest]
        return top[0][1:] if len(top) == 1 else (None, None)

    def shared_tour(self, player_a, player_b):
        """Gemeinsame Tour zweier Namen aus den Daten, None bei verschiedenen oder unbekannten Touren."""
        a, b = self.tour.get(player_a), self.tour.get(player_b)
        return a if a is not None and a == b else None

    def search(self, query, n=8):
        """Ähnliche Spielernamen, z.B. für Vorschläge bei Tippfehlern."""
        names = sorted(set(self.players.values()))
        q = query.strip().lower()
        hits = [name for name in names if q and q in name.lower()]
        return (hits + [m for m in get_close_matches(query, names, n=n, cutoff=0.5) if m not in hits])[:n]

    def player_info(self, name, surface=None, n_last=10):
        """Form, Ranking, ELO und letzte Matches eines Spielers (Name wie in den Daten)."""
        matches = self.matches.get(name, [])
        last = matches[-n_last:][::-1]
        on_surface = [m for m in matches if m['surface'] == surface] if surface else []
        return {
            'name': name,
            'rank': self.ranks.get(name),
            'elo': round(self.elo.get(name, 1500)),
            'n_matches': len(matches),
            'last': last,
            'last_wins': sum(m['won'] for m in last),
            'surface_wins': sum(m['won'] for m in on_surface),
            'surface_matches': len(on_surface),
        }

    def h2h_record(self, a, b):
        """(Siege a, Siege b) in den geladenen Daten."""
        stats = self.h2h.get(tuple(sorted((a, b))))
        if stats is None:
            return 0, 0
        return (stats['wins1'], stats['wins2']) if stats['p1'] == a else (stats['wins2'], stats['wins1'])

    def surface_for(self, tournament=None, players=(), match_date=None):
        """
        Untergrund automatisch: (Untergrund, Quelle). Zuerst über den Turniernamen
        (build._tourney_lookup auf allen Matches), sonst das laufende Turnier der Spieler
        (letztes Match vor höchstens CURRENT_TOURNEY_DAYS Tagen), sonst DEFAULT_SURFACE.
        """
        if tournament:
            found = self._surface_lookup(tournament)
            if found:
                return found, 'tournament'
        day = pd.Timestamp(match_date or date.today()).date()
        recent = [self.matches[p][-1] for p in players if self.matches.get(p)]
        recent = [m for m in recent if 0 <= (day - m['date']).days <= CURRENT_TOURNEY_DAYS]
        if recent:
            return max(recent, key=lambda m: m['date'])['surface'], 'current'
        return DEFAULT_SURFACE, 'default'

    # ------------------------------------------------------------ Vorhersage

    def _elo2_prob(self, pA, pB, surface, best_of=3):
        return self.elo2.prob(self.tour.get(pA, 'atp'), pA, pB, surface, best_of)

    def _last_in(self, player, edition):
        """Letztes Match des Spielers in der Austragung (Tour, tourney_id), None ohne Match dort."""
        tid = edition[1]
        return next((m for m in reversed(self.matches.get(player, [])) if m.get('tourney_id') == tid), None)

    def _running(self, edition, players, day):
        """
        Läuft die Austragung für diese Spieler noch? Kein Finale in den Daten, letztes Match höchstens
        CURRENT_TOURNEY_DAYS zurück, und keiner der beiden hat dort schon verloren. Sonst ist das nächste Match eine
        neue Austragung (wöchentliche ITF-/Challenger-Turniere mit gleichem Namen, das Turnier der Vorwoche).
        """
        ed = self.editions.get(edition)
        if ed is None or ed['final'] or not 0 <= (day - ed['last']).days <= CURRENT_TOURNEY_DAYS:
            return False
        return all(m is None or m['won'] for m in (self._last_in(p, edition) for p in players))

    def tourney_for(self, tournament=None, players=(), match_date=None, rnd=None, level=None):
        """
        Turnier-Angaben für context und speed (#51, #54): dict mit tourney_id, tourney_name, tourney_level, level,
        tourney_ioc und round, so wie prepare_matches sie für dieses Match hätte.

        Austragung: Läuft eine Austragung mit diesem Namen für beide Spieler noch (_running), ist es diese (gleiche
        tourney_id, der Turnierverlauf zählt). Sonst die laufende Austragung der Spieler (ihr letztes Match war dort ein
        Sieg vor dem Finale), auch wenn der Name nicht passt (Sponsornamen). Sonst eine neue Austragung mit Namen,
        Kategorie und Land der letzten mit diesem Namen (bei mehreren Levels mit gleichem Namen die des angegebenen
        Levels, sonst die jüngste). rnd: Runde, wenn der Aufrufer sie kennt, sonst die nach dem letzten Sieg der Spieler
        in der laufenden Austragung (NEXT_ROUND) oder leer. level: 'main', 'challenger' oder 'itf'; ein angegebenes
        Level gilt immer.
        """
        day = pd.Timestamp(match_date or date.today()).date()
        tours = {self.tour.get(p) for p in players if p in self.tour} or {'atp'}
        tour = next(iter(tours)) if len(tours) == 1 else self.tour.get(players[0], 'atp')
        by_level = self._edition_of.get((tour, tourney_key(tournament)), {}) if tournament else {}
        named = [by_level[level]] if level in by_level else \
            sorted(by_level.values(), key=lambda e: self.editions[e]['last'], reverse=True)
        running = next((e for e in named if self._running(e, players, day)), None)
        if running is None:
            # laufende Austragung der Spieler: letztes Match ein Sieg vor dem Finale, höchstens CURRENT_TOURNEY_DAYS her
            own = [self.matches[p][-1] for p in players if self.matches.get(p)]
            own = sorted(((tour, m['tourney_id']) for m in own if m.get('tourney_id') and m['won']
                          and m['round'].upper() != 'F' and 0 <= (day - m['date']).days <= CURRENT_TOURNEY_DAYS),
                         key=lambda e: self.editions[e]['last'], reverse=True)
            running = next((e for e in own if self._running(e, players, day)
                            and (level is None or self.editions[e]['level'] == level)), None)
        ed = self.editions[running] if running else (self.editions[named[0]] if named else None)
        name = ed['tourney_name'] if ed else _text(tournament)
        lvl = level or (ed['level'] if ed else 'main')
        same = ed is not None and ed['level'] == lvl
        info = {'tourney_id': ed['tourney_id'] if running else (f"live:{name}" if name else ''),
                'tourney_name': name,
                'tourney_level': ed['tourney_level'] if same else '',
                'level': lvl,
                'tourney_ioc': ed['tourney_ioc'] if ed and ed['tourney_ioc'] else
                (tourney_country(tournament) if tournament else ''),
                'round': _text(rnd).upper()}
        if not info['round'] and running:
            nxt = {NEXT_ROUND.get(m['round'].upper(), '') for m in (self._last_in(p, running) for p in players)
                   if m is not None}
            info['round'] = nxt.pop() if len(nxt) == 1 else ''
        return info

    def predict(self, player_a, player_b, surface=None, match_date=None, tournament=None, best_of=None, rnd=None,
                level=None, tour=None):
        """
        Wahrscheinlichkeit, dass player_a gewinnt. Namen dürfen im Bookie-Format sein, aufgelöst werden sie gemeinsam
        (resolve_pair). tour ('atp'/'wta'), wenn der Aufrufer sie kennt; wer schon aufgelöste Namen übergibt, gibt
        die Tour mit (shared_tour), damit ein ATP-Name nicht erneut zum WTA-Namensvetter aufgelöst wird (#124).
        surface=None bestimmt den Untergrund automatisch (siehe surface_for), ein Wert überschreibt das.
        best_of=None: 5 bei Grand Slams der Herren (laut Turniername), sonst 3.
        rnd ('R32', 'QF', ...) und level ('main', 'challenger', 'itf'): falls bekannt, für die Gruppe context
        (siehe tourney_for); ohne sie wird die Runde aus dem Turnierverlauf bestimmt.
        Gibt None zurück, wenn ein Spieler nicht in den Daten ist.
        """
        pA, pB = self.resolve_pair(player_a, player_b, tour)
        if pA is None or pB is None or pA == pB:
            return None
        match_date = pd.Timestamp(match_date or date.today())
        if surface:
            surface_source = 'manual'
        else:
            surface, surface_source = self.surface_for(tournament, (pA, pB), match_date)
        tourney = self.tourney_for(tournament, (pA, pB), match_date, rnd, level)
        if best_of is None:
            slam = tournament and any(g in tournament.lower() for g in GRAND_SLAMS)
            best_of = 5 if slam and self.tour.get(pA) == 'atp' else 3

        prob_a = float(self._proba(pA, pB, surface, match_date, tourney, best_of))

        n_a, n_b = len(self.matches[pA]), len(self.matches[pB])
        warnings = [f"{p}: nur {n} Matches in der Historie" for p, n in ((pA, n_a), (pB, n_b)) if n < MIN_HISTORY]
        if self.tour.get(pA) != self.tour.get(pB):
            warnings.append(f"{pA} und {pB} spielen auf verschiedenen Touren")
        return Prediction(pA, pB, prob_a, 1 - prob_a, n_a, n_b, warnings, surface, surface_source, self.model_name)

    def predict_proba(self, match):
        """
        Einheitliches Interface für Dashboard und Backtest: match = {'player_a', 'player_b', optional
        'surface', 'date', 'tournament', 'best_of', 'round', 'level', 'tour'} -> P(player_a gewinnt), None wenn unbekannt.
        """
        pred = self.predict(match['player_a'], match['player_b'], surface=match.get('surface'),
                            match_date=match.get('date'), tournament=match.get('tournament'),
                            best_of=match.get('best_of'), rnd=match.get('round'), level=match.get('level'),
                            tour=match.get('tour'))
        return None if pred is None else pred.prob_a

    def _proba(self, pA, pB, surface, match_date, tourney, best_of):
        if self.model_name == 'elo2':
            return self._elo2_prob(pA, pB, surface, best_of)
        return self._gbdt_proba(pA, pB, surface, match_date, tourney, best_of)

    def _gbdt_proba(self, pA, pB, surface, match_date, tourney, best_of):
        from .evaluation.predictors import MISSING_RANK
        from .models.gbdt import add_elo2
        tour = self.tour.get(pA, 'atp')
        meta_a, meta_b = self.meta.get(pA, {}), self.meta.get(pB, {})
        # Ohne bekannten Rang wie im Training (prepare_matches) MISSING_RANK. Rang 0 würde zu NaN, und NaN setzt
        # LightGBM bei Features, die im Training nie NaN waren, auf 0: wie ein Rang besser als Platz 1.
        m = {**tourney, 'tour': tour, 'player_a': pA, 'player_b': pB, 'label': 1, 'date': match_date,
             'surface': surface, 'best_of': best_of, 'court': '',
             'elo_a': self.elo.get(pA, 1500), 'elo_b': self.elo.get(pB, 1500),
             'rank_a': self.ranks.get(pA, MISSING_RANK), 'rank_b': self.ranks.get(pB, MISSING_RANK),
             **{f'winner_{k}': meta_a.get(k, '') for k in ('dob', 'hand', 'ioc')},
             **{f'loser_{k}': meta_b.get(k, '') for k in ('dob', 'hand', 'ioc')}}
        # Mit den Gruppen aus live_groups (alle Touren); das Modell nimmt davon seine Spalten
        row = pd.DataFrame([self.features.row(m)])
        elo2 = {}
        for x, p in (('a', pA), ('b', pB)):
            overall, surf, mix, n = self.elo2.rating(tour, p, surface)
            elo2.update({f'elo2_{x}': overall, f'elo2_surf_{x}': surf, f'elo2_mix_{x}': mix, f'elo2_n_{x}': n})
        elo2['elo2_prob_a'] = self._elo2_prob(pA, pB, surface, best_of)
        row = add_elo2(row, pd.DataFrame([elo2]))
        return float(self.gbdt[tour].predict(row)[0])


@lru_cache(maxsize=200_000)
def _flip_score(score):
    """Ergebnis aus Sicht des Verlierers: '6-4 6-7(1) RET' -> '4-6 7(1)-6 RET'."""
    def flip(token):
        m = re.fullmatch(r"(\d+)-(\d+)(\(\d+\))?", token)
        if not m:
            return token
        a, b, tb = m.group(1), m.group(2), m.group(3) or ""
        # Tiebreak-Punkte des Satzverlierers stehen immer am Satzende: 7-6(3) -> 6-7(3)
        return f"{b}-{a}{tb}"
    return " ".join(flip(t) for t in score.split())


def _base(name):
    """Name ohne den Zusatz WTA_SUFFIX."""
    return name[:-len(WTA_SUFFIX)] if isinstance(name, str) and name.endswith(WTA_SUFFIX) else name


def _text(value):
    if type(value) is str:  # der Normalfall, ohne den Umweg über pd.notna
        return value
    return str(value) if pd.notna(value) else ''
