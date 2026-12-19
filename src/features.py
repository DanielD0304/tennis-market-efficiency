"""
Flache Feature-Tabelle für tabellarische Modelle (Phase 3, LightGBM): eine Zeile pro Match aus Sicht
von Spieler A (A/B-Zuordnung wie im Backtest, evaluation.predictors.prepare_matches).

Alle Werte stammen ausschließlich aus Matches, die in der echten Reihenfolge (chronology.py) VOR dem
Match liegen. Die Tabelle entsteht in einem Durchlauf: erst wird die Zeile aus dem aktuellen Stand
gebaut, danach fließt das Ergebnis in den Stand ein. tests/test_features.py erzwingt das.

    from src.evaluation.predictors import prepare_matches
    from src.features import feature_table
    table = feature_table(prepare_matches(df))
"""
import math
from collections import defaultdict, deque
from functools import lru_cache, partial

import numpy as np
import pandas as pd

from .elo import is_retired
from .feature_groups import GROUP_INPUT_COLUMNS, GroupState
from .score import parse_score

# Fehlt die Spielzeit (tennis-data, ESPN), wird sie für die Müdigkeit aus den Games geschätzt
MINUTES_PER_GAME = 4.4
FATIGUE_WINDOWS = (7, 14)
FORM_WINDOW = 10      # letzte N Matches für Form-Werte
SURFACE_WINDOW = 20   # letzte N Matches auf dem Untergrund
MAX_FATIGUE_DAYS = max(FATIGUE_WINDOWS)

# Werte pro Spieler; in der Tabelle als <name>_a, <name>_b und <name>_diff (= a - b)
PLAYER_FEATURES = [
    'elo', 'log_rank', 'n_matches', 'win_rate', 'game_share', 'set_share', 'tiebreak_rate',
    'retired_rate', 'surface_win_rate', 'surface_matches', 'days_since_last', 'retired_last',
] + [f'fatigue_{k}_{d}d' for d in FATIGUE_WINDOWS for k in ('matches', 'sets', 'minutes')] \
  + ['age', 'left_handed', 'home']
MATCH_FEATURES = ['best_of_5', 'indoor', 'surf_hard', 'surf_clay', 'surf_grass', 'surf_carpet',
                  'h2h_wins_a', 'h2h_wins_b', 'h2h_pct_a', 'elo_prob_a']
KEY_COLUMNS = ['match_id', 'date', 'year', 'tour', 'player_a', 'player_b', 'label', 'status']


def is_walkover(row):
    """Kampflose Siege sind keine gespielten Matches und fließen nicht in Historie/ELO ein."""
    return str(row.get('status', '')) == 'W/O' or 'W/O' in str(row.get('score', ''))


@lru_cache(maxsize=200_000)
def _score(score):
    return parse_score(score)


def _num(value, default=0.0):
    try:
        v = float(value)
    except (TypeError, ValueError):
        return default
    return default if math.isnan(v) else v


def _text(value):
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ''
    return str(value)


def is_home(ioc, tourney_ioc):
    return 1 if ioc and tourney_ioc and ioc == tourney_ioc else 0


def age_years(dob, current_date):
    """Alter am Matchtag in Jahren (None, wenn das Geburtsdatum fehlt)."""
    dob = _text(dob)[:8]
    if len(dob) != 8 or current_date is None or pd.isna(current_date) or not dob.isdigit():
        return None
    try:
        born = pd.Timestamp(f"{dob[:4]}-{dob[4:6]}-{dob[6:8]}")
    except ValueError:
        return None
    return (current_date - born).days / 365.25


# Ein gemeinsames partial statt lambda: der Stand ist picklebar (Cache in predict.py), und das Objekt steht nur einmal drin
_surface_results = partial(deque, maxlen=SURFACE_WINDOW)


class _Player:
    __slots__ = ('recent', 'surface', 'days', 'n', 'last_date', 'last_retired')

    def __init__(self):
        self.recent = deque(maxlen=FORM_WINDOW)          # (won, game_share, set_share, tiebreaks, retired)
        self.surface = defaultdict(_surface_results)     # Untergrund -> [won]
        self.days = deque()                               # (Datum, Sätze, Minuten) für die Müdigkeit
        self.n = 0
        self.last_date = None
        self.last_retired = 0  # hat der Spieler sein letztes Match aufgegeben?


def _mean(values, default=np.nan):
    return float(np.mean(values)) if values else default


def _player_row(state, surface, date, elo, rank, dob, hand, ioc, tourney_ioc):
    recent = list(state.recent)
    on_surface = list(state.surface[surface]) if surface else []
    out = {
        'elo': elo,
        'log_rank': math.log(rank + 1) if rank and rank > 0 else np.nan,
        'n_matches': state.n,
        'win_rate': _mean([r[0] for r in recent]),
        'game_share': _mean([r[1] for r in recent]),
        'set_share': _mean([r[2] for r in recent]),
        'tiebreak_rate': _mean([r[3] for r in recent]),
        'retired_rate': _mean([r[4] for r in recent]),
        'surface_win_rate': _mean(on_surface),
        'surface_matches': len(on_surface),
        'days_since_last': (date - state.last_date).days if state.last_date is not None else np.nan,
        'retired_last': state.last_retired,
    }
    for days in FATIGUE_WINDOWS:
        threshold = date - pd.Timedelta(days=days)
        window = [d for d in state.days if threshold <= d[0] <= date]
        out[f'fatigue_matches_{days}d'] = len(window)
        out[f'fatigue_sets_{days}d'] = sum(d[1] for d in window)
        out[f'fatigue_minutes_{days}d'] = sum(d[2] for d in window)
    age = age_years(dob, date)
    out['age'] = age if age is not None else np.nan
    out['left_handed'] = 1 if hand == 'L' else 0
    out['home'] = is_home(ioc, tourney_ioc)
    return out


def _update(state, date, surface, won, score, minutes, retired_self, retired_match):
    games = score.games_w + score.games_l
    state.recent.append((int(won), score.game_share(won) if score.valid else 0.5,
                         score.set_share(won) if score.valid else 0.5,
                         score.tiebreaks / max(score.n_sets, 1), int(retired_match)))
    state.surface[surface].append(int(won))
    state.days.append((date, score.n_sets, minutes if minutes > 0 else games * MINUTES_PER_GAME))
    while state.days and (date - state.days[0][0]).days > MAX_FATIGUE_DAYS:
        state.days.popleft()
    state.n += 1
    state.last_date = date
    state.last_retired = int(retired_self)


class FeatureBuilder:
    """
    Stand aller Spieler einer Datenbasis. row(m) baut die Feature-Zeile für ein Match aus dem aktuellen
    Stand (ohne ihn zu ändern), update(m) schreibt das Ergebnis ein. feature_table ruft beides im
    Wechsel auf, predict.MatchPredictor nutzt row() für Matches, die noch nicht gespielt sind.
    m: Dict mit den Spalten von prepare_matches (player_a/b, label, date, surface, ...).
    groups: Zusatzgruppen aus feature_groups.py ('serve', 'form', 'elox', 'market', 'activity', 'elop', 'context',
    'entry', Matchup aus #54), Standard keine.
    """

    def __init__(self, groups=()):
        self.players = defaultdict(_Player)  # (Tour, Name) -> Stand
        self.h2h = defaultdict(int)          # (Tour, Sieger, Verlierer) -> Siege
        self.extra = GroupState(groups) if groups else None

    def extra_values(self, m):
        """Werte der Zusatzgruppen in der Reihenfolge von self.extra.columns (Stand vor dem Match)."""
        return self.extra.values(_text(m.get('tour')) or 'atp', m['player_a'], m['player_b'], m['date'],
                                 _text(m.get('surface')), int(_num(m.get('best_of'), 3)) or 3, m=m)

    def row(self, m, with_extra=True):
        tour = _text(m.get('tour')) or 'atp'
        a, b = m['player_a'], m['player_b']
        a_won = int(m['label']) == 1
        date = m['date']
        surface = _text(m.get('surface'))
        tourney_ioc = _text(m.get('tourney_ioc'))
        side_a, side_b = ('winner', 'loser') if a_won else ('loser', 'winner')
        best_of = int(_num(m.get('best_of'), 3)) or 3

        row = {k: m.get(k) for k in KEY_COLUMNS}
        feats = {}
        for p, side, x in ((a, side_a, 'a'), (b, side_b, 'b')):
            feats[x] = _player_row(self.players[(tour, p)], surface, date, _num(m.get(f'elo_{x}'), np.nan),
                                   _num(m.get(f'rank_{x}'), 0), m.get(f'{side}_dob'), _text(m.get(f'{side}_hand')),
                                   _text(m.get(f'{side}_ioc')), tourney_ioc)
        for f in PLAYER_FEATURES:
            row[f'{f}_a'], row[f'{f}_b'] = feats['a'][f], feats['b'][f]
            row[f'{f}_diff'] = feats['a'][f] - feats['b'][f]
        wins_a, wins_b = self.h2h[(tour, a, b)], self.h2h[(tour, b, a)]
        row.update({
            'best_of_5': int(best_of == 5),
            'indoor': int(_text(m.get('court')) == 'Indoor'),
            'surf_hard': int(surface == 'Hard'), 'surf_clay': int(surface == 'Clay'),
            'surf_grass': int(surface == 'Grass'), 'surf_carpet': int(surface == 'Carpet'),
            'h2h_wins_a': wins_a, 'h2h_wins_b': wins_b,
            'h2h_pct_a': wins_a / (wins_a + wins_b) if wins_a + wins_b else 0.5,
            'elo_prob_a': 1 / (1 + 10 ** ((row['elo_b'] - row['elo_a']) / 400)),
        })
        if with_extra and getattr(self, 'extra', None) is not None:
            row.update(zip(self.extra.columns, self.extra_values(m)))
        return row

    def update(self, m):
        tour = _text(m.get('tour')) or 'atp'
        a, b = m['player_a'], m['player_b']
        a_won = int(m['label']) == 1
        date = m['date']
        # W/O ist kein gespieltes Match; nur die Gruppe activity merkt sich, wer es abgegeben hat (#48)
        if is_walkover(m):
            if getattr(self, 'extra', None) is not None:
                self.extra.walkover(tour, a, b, a_won, date)
            return
        surface = _text(m.get('surface'))
        score = _score(_text(m.get('score')))
        retired = is_retired(m)
        winner, loser = (a, b) if a_won else (b, a)
        minutes = _num(m.get('minutes'))
        _update(self.players[(tour, winner)], date, surface, True, score, minutes, False, retired)
        # Bei RET/DEF gibt immer der Verlierer auf
        _update(self.players[(tour, loser)], date, surface, False, score, minutes, retired, retired)
        self.h2h[(tour, winner, loser)] += 1
        if getattr(self, 'extra', None) is not None:
            self.extra.update(m, tour, a, b, a_won, date, surface, score, retired)


FEATURE_COLUMNS = MATCH_FEATURES + [f'{f}_{x}' for f in PLAYER_FEATURES for x in ('a', 'b', 'diff')]
# Spalten von prepare_matches, die FeatureBuilder.row und update lesen
INPUT_COLUMNS = list(dict.fromkeys(KEY_COLUMNS + [
    'surface', 'tourney_ioc', 'best_of', 'court', 'score', 'minutes', 'elo_a', 'elo_b', 'rank_a', 'rank_b',
    'winner_dob', 'loser_dob', 'winner_hand', 'loser_hand', 'winner_ioc', 'loser_ioc']))


def fill_features(matches, builder, out, extra_at=None):
    """
    Schreibt die FEATURE_COLUMNS je Match in die ersten Spalten von out (vorab angelegt, eine Zeile pro Match
    in der Reihenfolge von matches). Liest nur INPUT_COLUMNS als Spalten-Arrays statt to_dict('records') über alle
    Spalten. Erst die Zeile aus dem Stand VOR dem Match, dann fließt das Ergebnis ein.
    Hat der builder Zusatzgruppen (feature_groups.py), stehen ihre Spalten ab extra_at (Standard: direkt hinter den
    FEATURE_COLUMNS); dafür liest er zusätzlich GROUP_INPUT_COLUMNS.
    """
    from .data_loader import records
    extra = getattr(builder, 'extra', None)
    n = len(FEATURE_COLUMNS)
    columns = INPUT_COLUMNS
    if extra is not None:
        columns = list(dict.fromkeys(INPUT_COLUMNS + GROUP_INPUT_COLUMNS))
        lo = n if extra_at is None else extra_at
        hi = lo + len(extra.columns)
    for i, m in enumerate(records(matches, columns)):
        row = builder.row(m, with_extra=False)  # erst die Zeile aus dem Stand VOR dem Match ...
        out[i, :n] = [row[c] for c in FEATURE_COLUMNS]
        if extra is not None:
            out[i, lo:hi] = builder.extra_values(m)
        builder.update(m)                       # ... dann fließt das Ergebnis ein
    return out


def table_frame(matches, values, columns):
    """KEY_COLUMNS aus matches plus die Feature-Matrix values (ein Block, ohne Kopie) als DataFrame."""
    table = pd.DataFrame(values, columns=columns, copy=False)
    for i, c in enumerate(KEY_COLUMNS):
        table.insert(i, c, matches[c].to_numpy() if c in matches.columns else None)
    return table


def feature_table(matches, builder=None, groups=()):
    """
    matches: Ausgabe von evaluation.predictors.prepare_matches (A/B-Sicht, mit elo_a/elo_b).
    -> DataFrame mit KEY_COLUMNS, MATCH_FEATURES und <feature>_a/_b/_diff für PLAYER_FEATURES (float64 wie vor #80;
    float32 würde die LightGBM-Bins verschieben),
    in der Reihenfolge von matches (die schon chronologisch ist). builder: FeatureBuilder, der danach
    den Stand nach dem letzten Match hält (für Live-Vorhersagen). groups: Zusatzgruppen (feature_groups.py),
    ihre Spalten stehen hinter den Standard-Features (nur ohne eigenen builder nötig).
    """
    builder = builder if builder is not None else FeatureBuilder(groups)
    extra = getattr(builder, 'extra', None)
    columns = FEATURE_COLUMNS + (extra.columns if extra is not None else [])
    values = fill_features(matches, builder, np.empty((len(matches), len(columns)), np.float64))
    return table_frame(matches, values, columns)
