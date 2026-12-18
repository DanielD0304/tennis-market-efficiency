"""
Matchup-Features (#54): drei Teilgruppen für gbdt-Varianten, jede einzeln wählbar ('gbdt.speed', 'gbdt.lefty',
'gbdt.venue', alle zusammen 'gbdt.matchup'), angemeldet in feature_groups.py.

- speed: Court-Speed. Ass-Quote und Anteil gewonnener Aufschlagpunkte früherer Matches am selben Turnier, bereinigt
  um Aufschläger und Rückschläger (Rest gegen deren Vorwerte), dazu die Aufschlagabhängigkeit jedes Spielers und das
  Produkt aus beidem. Statt gehaltener Aufschlagspiele (w_SvGms fehlt in MODEL_COLUMNS) zählen Aufschlagpunkte: gleiche
  Aussage, weniger Rauschen.
- lefty: Ergebnis minus Elo2-Erwartung gegen Linkshänder bzw. gegen die Hand des heutigen Gegners.
- venue: Ergebnis minus Elo2-Erwartung bei diesem Turnier in früheren Austragungen, dazu Indoor- und Outdoor-Bilanz.

Turniere werden über den Namen zugeordnet (tourney_key), nicht über die tourney_id, die je Quelle wechselt. Der
Schlüssel kommt allein aus der Zeile selbst (Name, sonst Land): build._tourney_lookup braucht alle Zeilen vorab und
lässt den neuesten Eintrag gewinnen, das wäre ein Blick nach vorn und im Live-Pfad nicht dasselbe.

Wie in feature_groups.py: values() liest nur den Stand VOR dem Match, update() schreibt das Match danach ein. Ergebnis,
Stats und Elo2-Erwartung des Matches selbst werden nur in update() gelesen.

Andere Matches desselben Tages zählen für die Werte aus dem Feld (Turnier-Geschwindigkeit, Tour-Schnitt) nicht: Die
Sortierung innerhalb eines Tages (Runde, match_num) sagt nicht, was wirklich vorher gespielt wurde, und vor dem Spiel
gibt es diese Matches live meist nicht. Court-Beobachtungen tragen deshalb ihr Datum, der Tour-Schnitt sammelt einen
Tag erst getrennt und nimmt ihn ab dem Folgetag auf. Die eigenen Matches eines Spielers am selben Tag zählen weiter
(er spielt sie nacheinander).

Die Konstanten sind Startwerte ohne Tuning.
"""
import math
import re
import unicodedata
from collections import defaultdict, deque
from functools import lru_cache, partial

from .sources.build import STOPWORDS

COURT_WINDOW = 300          # letzte N Aufschlag-Beobachtungen (ein Match = zwei) je Turnier
MIN_COURT_OBS = 20          # darunter ist die Turnier-Geschwindigkeit NaN
PLAYER_STAT_WINDOW = 50     # letzte N Stat-Matches je Spieler für die Vorwerte
MIN_PLAYER_STATS = 5        # darunter gilt für den Spieler der Tour-Schnitt
RES_WINDOW = 40             # letzte N Reste je Bilanz (gegen Linkshänder, indoor, ...)
TOURNEY_WINDOW = 30         # letzte N Matches je Spieler und Turnier
SHRINK = 10.0               # Rest = Summe / (n + SHRINK), zieht dünne Bilanzen zur 0
TOUR_DECAY = 20_000         # Tour-Schnitt gleitend: ältere Stat-Matches verlieren je Match den Anteil 1/TOUR_DECAY
EDITION_GAP_DAYS = 20       # Matches am selben Turnier, die weniger lange zurückliegen, gehören zur selben Austragung

SPEED_FEATURES = ['ace_dep', 'serve_dep', 'court_ace_x', 'court_spw_x']
LEFTY_FEATURES = ['lefty_res', 'lefty_n', 'hand_res']
VENUE_FEATURES = ['tourney_res', 'tourney_n', 'indoor_res', 'cond_res']
MATCHUP_PLAYER_FEATURES = {'speed': SPEED_FEATURES, 'lefty': LEFTY_FEATURES, 'venue': VENUE_FEATURES}
# Werte des Matches, gleich aus Sicht von A und B (kein _a am Ende: models.gbdt.swap lässt sie stehen)
MATCHUP_SHARED_FEATURES = {'speed': ['court_ace', 'court_spw', 'court_n']}
MATCHUP_ALIASES = {'matchup': tuple(MATCHUP_PLAYER_FEATURES)}
# Rohspalten zusätzlich zu features.INPUT_COLUMNS und den Stat-Spalten (alle in predictors.MODEL_COLUMNS)
MATCHUP_INPUT_COLUMNS = ['tourney_name', 'tourney_ioc', 'court', 'winner_hand', 'loser_hand', 'elo2_prob_a']

_NAN = float('nan')
# Zusätzlich zu build.STOPWORDS: Tour-Präfixe und Zusätze der Märkte ('ATP Vienna Open', 'US Open Women Singles')
_DROP = STOPWORDS | {'wta', 'itf', 'challenger', 'ch', 'women', 'womens', 'ladies', 'singles', 'qualies',
                     'qualifying', 'qualifiers', 'rr', 'qf', 'sf', 'f'}  # Runden in 'Davis Cup Finals QF: ...'
_ALIAS = {'french': 'rolandgarros', 'frenchopen': 'rolandgarros'}
_res_rows = partial(deque, maxlen=RES_WINDOW)  # partial statt lambda: der Stand bleibt picklebar (predict.py)
_tour_sums = partial(list, (0.0, 0.0, 0.0))


def _num(value, default=_NAN):
    try:
        v = float(value)
    except (TypeError, ValueError):
        return default
    return default if math.isnan(v) else v


def _text(value):
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ''
    return str(value)


@lru_cache(maxsize=50_000)
def tourney_key(name, ioc=''):
    """
    Turnier-Schlüssel aus dem Namen: Wörter ohne Ziffern, Präfixe und Füllwörter, zusammengeschrieben.
    'Cincinnati Masters' und 'ATP Cincinnati' -> 'cincinnati', "'s-Hertogenbosch" und 'ATP S-Hertogenbosch'
    -> 'shertogenbosch', 'Adelaide 1' -> 'adelaide', 'Davis Cup Finals QF: ARG vs GER' -> 'davisfinals'.
    Bleibt nichts übrig ('Open 3'), dient das Land des Turniers als Schlüssel ('ioc:GER'), sonst ''.
    """
    s = unicodedata.normalize("NFKD", _text(name).split(':')[0])
    s = "".join(c for c in s if not unicodedata.combining(c)).lower()
    words = [re.sub(r"[^a-z]", "", w) for w in s.split() if not any(c.isdigit() for c in w)]
    key = "".join(w for w in words if w and w not in _DROP)
    key = _ALIAS.get(key, key)
    if key:
        return key
    return f'ioc:{ioc}' if ioc else ''


class _Serve:
    """Gepoolte Aufschlag-/Returnwerte eines Spielers über die letzten Stat-Matches."""
    __slots__ = ('rows',)

    def __init__(self):
        self.rows = deque(maxlen=PLAYER_STAT_WINDOW)  # (Aufschlagpunkte, Asse, gewonnen, Returnpunkte, Asse gegen, gewonnen)

    def prior(self):
        """(Ass-Quote, Asse gegen sich, spw, rpw) oder None mit zu wenigen Stat-Matches."""
        if len(self.rows) < MIN_PLAYER_STATS:
            return None
        t = [sum(c) for c in zip(*self.rows)]
        if t[0] <= 0 or t[3] <= 0:
            return None
        return t[1] / t[0], t[4] / t[3], t[2] / t[0], t[5] / t[3]


class _Player:
    __slots__ = ('serve', 'vs_left', 'vs_right', 'indoor', 'outdoor')

    def __init__(self):
        self.serve = _Serve()
        self.vs_left, self.vs_right = _res_rows(), _res_rows()
        self.indoor, self.outdoor = _res_rows(), _res_rows()


def _shrunk(rows):
    return sum(rows) / (len(rows) + SHRINK) if rows else _NAN


def _hand(m, side):
    h = _text(m.get(f'{side}_hand')).upper()
    return h if h in ('L', 'R') else ''


def _stats(m, prefix):
    """(Aufschlagpunkte, Asse, gewonnene Aufschlagpunkte) einer Seite oder None."""
    svpt = _num(m.get(f'{prefix}_svpt'), 0.0)
    if svpt <= 0:
        return None
    won = min(_num(m.get(f'{prefix}_1stWon'), 0.0) + _num(m.get(f'{prefix}_2ndWon'), 0.0), svpt)
    return svpt, min(_num(m.get(f'{prefix}_ace'), 0.0), svpt), won


class MatchupState:
    """Stand für die Teilgruppen speed, lefty und venue, pro Tour getrennt."""

    def __init__(self, groups):
        self.groups = tuple(g for g in MATCHUP_PLAYER_FEATURES if g in groups)
        self.players = defaultdict(_Player)                              # (Tour, Name) -> Stand
        self.tour = defaultdict(_tour_sums)  # Tour -> (Punkte, Asse, gewonnen), gleitend über rund TOUR_DECAY Matches
        self.tour_day = {}                   # Tour -> [Datum, Matches, Punkte, Asse, gewonnen] des laufenden Tages
        self.courts = defaultdict(partial(deque, maxlen=COURT_WINDOW))   # (Tour, Turnier, Untergrund) -> (Datum, Reste)
        self.history = defaultdict(partial(deque, maxlen=TOURNEY_WINDOW))  # (Tour, Name, Turnier) -> (Datum, Rest)

    # ------------------------------------------------------------------ Lesen (Stand vor dem Match)

    def _tour_sums(self, tour, date):
        """Tour-Summen aus allen Tagen vor date (der laufende Tag zählt erst ab dem Folgetag)."""
        t = self.tour[tour]
        day = self.tour_day.get(tour)
        if day is None or not day[0] < date:
            return t
        keep = (1 - 1 / TOUR_DECAY) ** day[1]
        return [t[i] * keep + day[2 + i] for i in range(3)]

    def _tour_means(self, tour, date):
        pts, aces, won = self._tour_sums(tour, date)
        return (aces / pts, won / pts) if pts > 0 else (_NAN, _NAN)

    def _deps(self, x, tour_ace, tour_spw):
        """(Ass-Abhängigkeit, Aufschlag-Abhängigkeit): eigene Werte gegen den Tour-Schnitt, NaN ohne Vorwerte."""
        p = x.serve.prior()
        if p is None or tour_ace != tour_ace:
            return _NAN, _NAN
        ace, _, spw, rpw = p
        return ace - tour_ace, (spw - tour_spw) - (rpw - (1 - tour_spw))

    def _court(self, key, date):
        """(Ass-Rest, spw-Rest, Anzahl) aus Beobachtungen vor date; Matches desselben Tages zählen nicht."""
        rows = [r for r in self.courts.get(key, ()) if r[0] < date]
        if len(rows) < MIN_COURT_OBS:
            return _NAN, _NAN, len(rows)
        w = sum(r[1] for r in rows)
        return sum(r[1] * r[2] for r in rows) / w, sum(r[1] * r[3] for r in rows) / w, len(rows)

    def values(self, g, tour, a, b, m, date, surface):
        """(gemeinsame Werte, Werte A, Werte B) der Teilgruppe g."""
        xa, xb = self.players[(tour, a)], self.players[(tour, b)]
        a_won = int(_num(m.get('label'), 1)) == 1
        hand_a, hand_b = (_hand(m, 'winner'), _hand(m, 'loser')) if a_won else (_hand(m, 'loser'), _hand(m, 'winner'))
        key = tourney_key(_text(m.get('tourney_name')), _text(m.get('tourney_ioc')))
        if g == 'speed':
            tour_ace, tour_spw = self._tour_means(tour, date)
            court_ace, court_spw, n = self._court((tour, key, surface), date) if key else (_NAN, _NAN, 0)
            out = []
            for x in (xa, xb):
                ace_dep, serve_dep = self._deps(x, tour_ace, tour_spw)
                out.append([ace_dep, serve_dep, court_ace * ace_dep, court_spw * serve_dep])
            return [court_ace, court_spw, n], out[0], out[1]
        if g == 'lefty':
            out = []
            for x, opp in ((xa, hand_b), (xb, hand_a)):
                hand = _shrunk(x.vs_left) if opp == 'L' else _shrunk(x.vs_right) if opp == 'R' else _NAN
                out.append([_shrunk(x.vs_left), len(x.vs_left), hand])
            return [], out[0], out[1]
        # venue
        court = _text(m.get('court'))
        out = []
        for p, x in ((a, xa), (b, xb)):
            rows = self.history.get((tour, p, key)) if key else None
            earlier = [r for d, r in rows if (date - d).days > EDITION_GAP_DAYS] if rows else []
            cond = _shrunk(x.indoor) if court == 'Indoor' else _shrunk(x.outdoor) if court == 'Outdoor' else _NAN
            out.append([_shrunk(earlier), len(earlier), _shrunk(x.indoor), cond])
        return [], out[0], out[1]

    # ------------------------------------------------------------------ Schreiben (nach dem Match)

    def update(self, m, tour, a, b, a_won, date, surface):
        winner, loser = (a, b) if a_won else (b, a)
        xw, xl = self.players[(tour, winner)], self.players[(tour, loser)]
        key = tourney_key(_text(m.get('tourney_name')), _text(m.get('tourney_ioc')))
        if 'speed' in self.groups:
            self._speed(m, tour, key, surface, xw, xl, date)
        p_a = _num(m.get('elo2_prob_a'))
        if p_a != p_a:
            return
        res_w = 1.0 - (p_a if a_won else 1 - p_a)  # Ergebnis minus Erwartung aus Sicht des Siegers
        if 'lefty' in self.groups:
            for x, opp, res in ((xw, _hand(m, 'loser'), res_w), (xl, _hand(m, 'winner'), -res_w)):
                if opp:
                    (x.vs_left if opp == 'L' else x.vs_right).append(res)
        if 'venue' in self.groups:
            court = _text(m.get('court'))
            for p, x, res in ((winner, xw, res_w), (loser, xl, -res_w)):
                if key:
                    self.history[(tour, p, key)].append((date, res))
                if court == 'Indoor':
                    x.indoor.append(res)
                elif court == 'Outdoor':
                    x.outdoor.append(res)

    def _speed(self, m, tour, key, surface, xw, xl, date):
        sw, sl = _stats(m, 'w'), _stats(m, 'l')
        if sw is None or sl is None:
            return
        tour_ace, tour_spw = self._tour_means(tour, date)
        prior_w, prior_l = xw.serve.prior(), xl.serve.prior()  # beide vor dem Einschreiben
        if key and tour_ace == tour_ace:
            for (svpt, aces, won), ps, pr in ((sw, prior_w, prior_l), (sl, prior_l, prior_w)):
                # Erwartung: Tour-Schnitt plus Abweichung des Aufschlägers plus Abweichung dessen, was der
                # Rückschläger sonst zulässt (fehlende Vorwerte zählen wie der Tour-Schnitt)
                ace_exp = tour_ace + (ps[0] - tour_ace if ps else 0.0) + (pr[1] - tour_ace if pr else 0.0)
                spw_exp = tour_spw + (ps[2] - tour_spw if ps else 0.0) + ((1 - pr[3]) - tour_spw if pr else 0.0)
                self.courts[(tour, key, surface)].append((date, svpt, aces / svpt - ace_exp, won / svpt - spw_exp))
        for x, own, opp in ((xw, sw, sl), (xl, sl, sw)):
            x.serve.rows.append((own[0], own[1], own[2], opp[0], opp[1], opp[0] - opp[2]))
        day = self.tour_day.get(tour)
        if day is not None and day[0] != date:  # neuer Tag: den vorigen in die Summen aufnehmen
            keep = (1 - 1 / TOUR_DECAY) ** day[1]
            self.tour[tour] = [self.tour[tour][i] * keep + day[2 + i] for i in range(3)]
            day = None
        if day is None:
            day = self.tour_day[tour] = [date, 0, 0.0, 0.0, 0.0]
        day[1] += 1
        for i in range(3):
            day[2 + i] += sw[i] + sl[i]
