"""
Kontext-Features für gbdt-Varianten (#51): Runde, Turnierkategorie, Turnierverlauf und Setzung/Entry.

Zwei Gruppen in feature_groups.py:
  - 'context' (Daten liegen vor): Runde als Ordnungszahl (sources.common.ROUND_ORDER, fehlend NaN, bei Markt-Quellen
    und live ohne Runde), Turnierkategorie als Ordnungszahl, Preisgeld-Stufe bei ITF/Challenger, Feldgröße aus der
    frühesten Hauptfeld-Runde des Turniers, Matches des Spielers im laufenden Turnier (davon Qualifikation) und
    Ergebnis minus Elo2-Erwartung des Spielers auf dieser Turnierkategorie und im Best-of-5.
  - 'entry' (#46): Setzung, Entry (Q, LL, WC, PR), Rang-Punkte, Feldgröße aus draw_size. Bei alten Dateien ohne
    die Spalten sind die Werte NaN bzw. 0. Die Anbindung der wöchentlichen Ranglisten bleibt bei #45.

Wie in features.py: values liest nur den Stand VOR dem Match und Angaben, die vor dem Match feststehen (Runde,
Turnier, Setzung, Entry, Rang-Punkte zum Turnierstart). update schreibt das gespielte Match danach ein; nur dort
werden Ergebnis und Elo2-Erwartung des Matches gelesen. tests/test_features.py erzwingt das.

Die Konstanten sind Startwerte ohne Tuning.
"""
import math
import re
from collections import defaultdict

from .sources.common import ROUND_ORDER

_NAN = float('nan')
RES_PRIOR = 5.0          # Residuen-Mittel = Summe / (n + RES_PRIOR), zieht wenige Matches Richtung 0
TOURNEY_KEEP_DAYS = 60   # Feldgröße je Turnier: ältere Turniere fallen aus dem Speicher
TOURNEY_PRUNE_AT = 20_000

# Turnierkategorie als Ordnungszahl. ITF 1, Challenger 2, Haupttour nach tourney_level (Sackmann/TML): A ist bei
# Sackmann 250 und 500 zusammen, I (WTA International/250) und W (WTA 125 und Sonderfälle 2021) liegen darunter.
MAIN_CATEGORY = {'D': 3.0, 'W': 4.0, 'I': 4.0, 'A': 4.5, 'P': 5.0, 'M': 6.0, 'PM': 6.0, 'O': 6.0, 'F': 7.0, 'G': 8.0}
ITF_CATEGORY, CHALLENGER_CATEGORY = 1.0, 2.0
CHALLENGER_TIERS = {50, 75, 80, 90, 100, 110, 125, 175}
# Kategorie -> Topf für das Residuum je Turnierkategorie
CAT_BUCKETS = ((8.0, 'slam'), (6.0, 'top'), (3.0, 'main'), (2.0, 'chal'), (1.0, 'itf'))

ROUND_LOG2 = {'F': 1, 'SF': 2, 'QF': 3, 'R16': 4, 'R32': 5, 'R64': 6, 'R128': 7}
ENTRY_FLAGS = (('entry_q', ('Q',)), ('entry_ll', ('LL',)), ('entry_wc', ('WC',)), ('entry_pr', ('PR', 'SR')))

CONTEXT_MATCH_FEATURES = ['round_ord', 'tourney_cat', 'prize_k', 'draw_log2']
CONTEXT_PLAYER_FEATURES = ['tm_matches', 'tm_quali', 'cat_res', 'cat_n', 'bo5_res', 'bo5_n']
ENTRY_MATCH_FEATURES = ['draw_size_log2']
ENTRY_PLAYER_FEATURES = ['seed', 'seeded'] + [f for f, _ in ENTRY_FLAGS] + ['log_pts']

# Rohspalten aus Sackmann/TML, die #46 durchreicht. Sie müssen in predictors.MODEL_COLUMNS stehen (über
# feature_groups.RAW_COLUMNS), sonst fallen sie in prepare_matches(columns=...) weg.
ENTRY_COLUMNS = ['winner_seed', 'loser_seed', 'winner_entry', 'loser_entry', 'winner_rank_points',
                 'loser_rank_points', 'draw_size']
# Spalten von prepare_matches, die values/update lesen (zusätzlich zu features.INPUT_COLUMNS)
CONTEXT_INPUT_COLUMNS = ['tourney_id', 'tourney_name', 'tourney_level', 'level', 'round', 'elo2_prob_a'] \
    + ENTRY_COLUMNS


def _text(value):
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ''
    return str(value).strip()


def _num(value):
    try:
        v = float(value)
    except (TypeError, ValueError):
        return _NAN
    return v


def round_ord(rnd):
    """Runde als Ordnungszahl (ROUND_ORDER), NaN wenn sie fehlt oder unbekannt ist."""
    return float(ROUND_ORDER.get(_text(rnd).upper(), _NAN))


def _prize(text):
    m = re.match(r'^[MW]?(\d+)', text)
    return float(m.group(1)) if m else _NAN


def tourney_category(level, tourney_level, tourney_name=''):
    """
    (Kategorie, Preisgeld-Stufe in Tausend) aus level, tourney_level und Turniername. Die Stufe gibt es nur bei ITF
    (15, 25, ..., aus tourney_level oder dem Namen 'M15 ...', 'W35+H ...') und Challenger (Zahl im Namen, falls eine
    bekannte Stufe), sonst NaN.
    """
    level, tl, name = _text(level).lower(), _text(tourney_level).upper(), _text(tourney_name)
    if level == 'itf' or tl in ('ITF', 'S') or tl[:1].isdigit():
        prize = _prize(tl) if tl[:1].isdigit() else _prize(name.upper())
        return ITF_CATEGORY, prize
    if level == 'challenger' or tl == 'C':
        tiers = [int(x) for x in re.findall(r'\b(\d{2,3})\b', name) if int(x) in CHALLENGER_TIERS]
        return CHALLENGER_CATEGORY, float(tiers[-1]) if tiers else _NAN
    return MAIN_CATEGORY.get(tl, _NAN), _NAN


def category_bucket(cat):
    if cat != cat:
        return None
    for lo, name in CAT_BUCKETS:
        if cat >= lo:
            return name
    return None


def _entry_side(m, a_won):
    """(Präfix für A, Präfix für B) der Sackmann-Spalten winner_*/loser_*."""
    return ('winner', 'loser') if a_won else ('loser', 'winner')


def _entry_values(m, prefix):
    seed = _num(m.get(f'{prefix}_seed'))
    seed = seed if seed == seed and seed > 0 else _NAN
    entry = _text(m.get(f'{prefix}_entry')).upper()
    pts = _num(m.get(f'{prefix}_rank_points'))
    return [seed, float(seed == seed)] + [float(entry in codes) for _, codes in ENTRY_FLAGS] \
        + [math.log1p(pts) if pts == pts and pts > 0 else _NAN]


class _Ctx:
    __slots__ = ('tm_key', 'tm_n', 'tm_q', 'res', 'bo5')

    def __init__(self):
        self.tm_key = None   # laufendes Turnier
        self.tm_n = 0        # gespielte Matches darin (ohne W/O)
        self.tm_q = 0        # davon Qualifikation
        self.res = {}        # Topf -> [Summe Ergebnis - Erwartung, n]
        self.bo5 = [0.0, 0]


class ContextState:
    """Stand für die Gruppen 'context' und 'entry'. Matches eines Turniers kommen in chronology-Reihenfolge."""

    def __init__(self):
        self.players = defaultdict(_Ctx)   # (Tour, Name) -> Stand
        self.tourneys = {}                 # (Tour, Turnier) -> [log2 Feldgröße, letztes Datum]

    @staticmethod
    def _tourney_key(m, tour):
        tid = _text(m.get('tourney_id')) or _text(m.get('tourney_name'))
        return (tour, tid) if tid else None

    def context_values(self, m, tour, a, b, best_of):
        """-> (Match-Werte in CONTEXT_MATCH_FEATURES, Werte A, Werte B in CONTEXT_PLAYER_FEATURES)."""
        rnd = _text(m.get('round')).upper()
        cat, prize = tourney_category(m.get('level'), m.get('tourney_level'), m.get('tourney_name'))
        key = self._tourney_key(m, tour)
        known = self.tourneys.get(key, (_NAN,))[0] if key else _NAN
        here = ROUND_LOG2.get(rnd, _NAN)
        seen = [v for v in (known, here) if v == v]
        draw = max(seen) if seen else _NAN
        bucket = category_bucket(cat)
        out = []
        for p in (a, b):
            x = self.players[(tour, p)]
            same = key is not None and x.tm_key == key
            s, n = x.res.get(bucket, (0.0, 0)) if bucket else (_NAN, 0)
            out.append([x.tm_n if same else 0, x.tm_q if same else 0,
                        s / (n + RES_PRIOR) if bucket else _NAN, n,
                        x.bo5[0] / (x.bo5[1] + RES_PRIOR), x.bo5[1]])
        return [round_ord(rnd), cat, prize, float(draw)], out[0], out[1]

    @staticmethod
    def entry_values(m, a_won):
        """-> (Match-Werte in ENTRY_MATCH_FEATURES, Werte A, Werte B in ENTRY_PLAYER_FEATURES)."""
        size = _num(m.get('draw_size'))
        pa, pb = _entry_side(m, a_won)
        return [math.log2(size) if size == size and size > 0 else _NAN], _entry_values(m, pa), _entry_values(m, pb)

    def update(self, m, tour, a, b, a_won, date, best_of):
        rnd = _text(m.get('round')).upper()
        key = self._tourney_key(m, tour)
        if key is not None:
            here = ROUND_LOG2.get(rnd)
            entry = self.tourneys.setdefault(key, [_NAN, date])
            if here is not None and not entry[0] >= here:
                entry[0] = float(here)
            entry[1] = date
            if len(self.tourneys) > TOURNEY_PRUNE_AT:
                self._prune(date)
        quali = rnd.startswith('Q')
        cat, _ = tourney_category(m.get('level'), m.get('tourney_level'), m.get('tourney_name'))
        bucket = category_bucket(cat)
        p_a = _num(m.get('elo2_prob_a'))
        res_a = (1.0 if a_won else 0.0) - p_a
        for p, res in ((a, res_a), (b, -res_a)):
            x = self.players[(tour, p)]
            if key is not None:
                if x.tm_key != key:
                    x.tm_key, x.tm_n, x.tm_q = key, 0, 0
                x.tm_n += 1
                x.tm_q += int(quali)
            if res == res:
                if bucket:
                    acc = x.res.setdefault(bucket, [0.0, 0])
                    acc[0] += res
                    acc[1] += 1
                if best_of == 5:
                    x.bo5[0] += res
                    x.bo5[1] += 1

    def _prune(self, date):
        old = [k for k, (_, d) in self.tourneys.items() if (date - d).days > TOURNEY_KEEP_DAYS]
        for k in old:
            del self.tourneys[k]
