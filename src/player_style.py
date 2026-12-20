"""Spielstil, Resultate gegen ähnliche Gegner und jüngste Punktleistung (#127).

Profile sind unveränderliche Momentaufnahmen. Nur update() liest die Statistik
und das Ergebnis eines Matches. Für frühere Gegner bleibt deren damaliges
Profil erhalten, auch wenn sie seitdem ganz anders spielen.
"""
import math
from collections import defaultdict, deque
from typing import NamedTuple


STYLE_FEATURES = ['style_aces', 'style_df', 'style_first_in', 'style_serve_gap',
                  'style_return_gap', 'style_balance', 'style_sd', 'style_n', 'style_days']
RESPONSE_FEATURES = ['similar_res', 'similar_contrast', 'similar_weight']
CONDITION_FEATURES = ['last_serve_change', 'last_return_change', 'last_serve_vs_return',
                      'last_return_vs_serve', 'last_df_change']
PROFILE_GROUPS = {'style': STYLE_FEATURES, 'response': RESPONSE_FEATURES, 'condition': CONDITION_FEATURES}

WINDOW = 30                   # letzte vollständige Statistikpaare pro Spieler
MIN_MATCHES = 5
OPPONENT_WINDOW = 60          # Gegner mit Profil vor der damaligen Begegnung
PRIOR = 8.0                   # Gewicht neutraler Beobachtungen
HALF_LIFE = 365               # Tage, für die gegnerspezifischen Residuen
# Feste Skalen der sechs Stilachsen in Anteilen, ohne Abstimmung auf den Ergebnissen.
SCALES = (0.04, 0.02, 0.05, 0.06, 0.05, 0.06)
NAN = float('nan')
UNKNOWN = (NAN,) * len(CONDITION_FEATURES)


class Service(NamedTuple):
    points: float
    first: float
    first_won: float
    second_won: float
    aces: float
    faults: float

    @property
    def won(self):
        return (self.first_won + self.second_won) / self.points

    @property
    def contested(self):
        """Punkte ohne Ass oder Doppelfehler, keine gemessenen Ballwechsel."""
        return self.points - self.aces - self.faults


def service(m, side):
    try:
        s = Service(*(float(m[f'{side}_{k}']) for k in ('svpt', '1stIn', '1stWon', '2ndWon', 'ace', 'df')))
    except (KeyError, TypeError, ValueError):
        return None
    if not all(map(math.isfinite, s)) or not (s.points > 0 and 0 <= s.first_won <= s.first <= s.points
            and 0 <= s.faults <= s.points - s.first - s.second_won and s.second_won >= 0
            and 0 <= s.aces <= s.first_won + s.second_won):
        return None
    return s


class Profile(NamedTuple):
    vector: tuple
    spw: float
    rpw: float
    sd: float


def _profile(rows):
    if len(rows) < MIN_MATCHES:
        return None
    own, opp = zip(*rows)
    a = Service(*map(sum, zip(*own)))
    b = Service(*map(sum, zip(*opp)))
    if not (0 < a.first < a.points and 0 < b.first < b.points):
        return None
    # Differenz erste/zweite Aufschläge, für den Return zweiter minus erster.
    def gap(s):
        return s.first_won / s.first - s.second_won / (s.points - s.first)

    # SPW - RPW trennt die Aufschlagabhängigkeit von der Gesamtstärke SPW + RPW.
    vector = (a.aces / a.points, a.faults / (a.points - a.first), a.first / a.points,
              gap(a), gap(b), a.won + b.won - 1)
    net = [x.won - y.won for x, y in rows]
    mean = sum(net) / len(net)
    sd = math.sqrt(sum((v - mean) ** 2 for v in net) / len(net))
    return Profile(vector, a.won, 1 - b.won, sd)


def _similarity(left, right):
    d2 = sum(((x - y) / scale) ** 2 for x, y, scale in zip(left, right, SCALES))
    return math.exp(-0.5 * d2 / len(SCALES))


class _Player:
    __slots__ = ('stats', 'profile', 'last_stats', 'opponents', 'condition')

    def __init__(self):
        self.stats = deque(maxlen=WINDOW)
        self.profile = self.last_stats = None
        self.opponents = deque(maxlen=OPPONENT_WINDOW)
        self.condition = UNKNOWN

    def style(self, date):
        p = self.profile
        axes = (*p.vector, p.sd) if p else (NAN,) * (len(SCALES) + 1)
        return [*axes, len(self.stats), (date - self.last_stats).days if self.last_stats is not None else NAN]

    def response(self, opponent, target, date):
        if target is None:
            return NAN, NAN, 0.0
        mass = overall = weighted = residual = 0.0
        for day, name, vector, result in self.opponents:
            if name == opponent:  # direkte Duelle stecken bereits im H2H
                continue
            age = 0.5 ** ((date - day).days / HALF_LIFE)
            weight = age * _similarity(vector, target.vector)
            mass += age
            overall += age * result
            weighted += weight
            residual += weight * result
        if not weighted:
            return NAN, NAN, 0.0
        return residual / (PRIOR + weighted), (residual - weighted * overall / mass) / (PRIOR + weighted), weighted

    def observe(self, date, name, previous, result, own, opp):
        if previous is not None and math.isfinite(result):
            self.opponents.append((date, name, previous.vector, result))
        # Bei fehlenden Zahlen des letzten Matches nie ein älteres als das letzte ausgeben.
        self.condition = UNKNOWN
        if own is None or opp is None:
            return
        p = self.profile
        if p and previous:
            seconds = own.points - own.first
            self.condition = (own.won - p.spw, 1 - opp.won - p.rpw, own.won - (1 - previous.rpw),
                              previous.spw - opp.won, own.faults / seconds - p.vector[1] if seconds else NAN)
        self.stats.append((own, opp))
        self.profile = _profile(self.stats)
        self.last_stats = date


class StyleState:
    def __init__(self):
        self.players = defaultdict(_Player)

    def values(self, group, tour, a, b, date):
        x, y = self.players[tour, a], self.players[tour, b]
        if group == 'style':
            return x.style(date), y.style(date)
        if group == 'response':
            return x.response(b, y.profile, date), y.response(a, x.profile, date)
        return x.condition, y.condition

    def update(self, tour, winner, loser, date, residual, sw, sl, retired):
        x, y = self.players[tour, winner], self.players[tour, loser]
        if retired:
            x.condition = y.condition = UNKNOWN
            return
        px, py = x.profile, y.profile
        x.observe(date, loser, py, residual, sw, sl)
        y.observe(date, winner, px, -residual, sl, sw)
