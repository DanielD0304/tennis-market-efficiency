"""
Zusatzgruppen für gbdt-Varianten ('gbdt.<gruppe>.<gruppe>', siehe models/gbdt.py und evaluation/experiment.py):
Aufschlag/Return (serve), Form gegen die Elo-Erwartung (form), weitere Elo-Varianten (elox), ein Rating aus
früheren Marktpreisen (market, und marketlag mit dem Preis erst ab Veröffentlichung, #49), Pausen und Comeback (activity) und Elo2 mit Pausen-Abschlag
(elop), beide aus activity.py (#48), sowie Runde, Turnierkategorie und Turnierverlauf (context) und Setzung, Entry
und Rang-Punkte (entry, Rohspalten seit #46), beide aus src/context.py (#51). Dazu der Anteil der letzten Matches mit
bekanntem Spielstand (known, #42).
Matchup-Gruppen speed, lefty und venue (Sammelname matchup) stehen in matchup.py (#54).
Spielstil, ähnliche Gegner und jüngste Leistung in player_style.py, Belastung in recovery.py (#127).

Nur auf Anforderung (FeatureBuilder(groups=...)). Welche Gruppen das Standard-gbdt je Tour nutzt, steht an genau einer
Stelle: DEFAULT_GROUPS unten (Messung #47, docs/experiments/log.csv). Backtest, Experiment-Runner, Live-Training
(models/gbdt.py) und Live-Vorhersage (predict.py) lesen sie von dort.

Wie in features.py gilt: values() liest nur den Stand VOR dem Match, update() schreibt das Match danach ein. Der
Marktpreis und die Stats des Matches selbst werden nur in update() gelesen. tests/test_features.py erzwingt das.

Die Konstanten sind Startwerte ohne Tuning (Branch claude/gbdt-features, Commit 29c1d82, übernommen mit #47).
"""
import heapq
import math
from collections import defaultdict, deque
from functools import partial

from .activity import ACTIVITY_FEATURES, ELOP_FEATURES, ELOP_MATCH_FEATURES, ActivityState
from .context import (CONTEXT_INPUT_COLUMNS, CONTEXT_MATCH_FEATURES, CONTEXT_PLAYER_FEATURES, ENTRY_COLUMNS,
                      ENTRY_MATCH_FEATURES, ENTRY_PLAYER_FEATURES, ContextState)
from .elo import expected, k_538
from .matchup import (MATCHUP_ALIASES, MATCHUP_INPUT_COLUMNS, MATCHUP_PLAYER_FEATURES, MATCHUP_SHARED_FEATURES,
                      MatchupState)
from .player_style import PROFILE_GROUPS, StyleState, service
from .recovery import RECOVERY_FEATURES, RecoveryState
from .score import _set_finished

STAT_WINDOW = 20             # letzte N Matches mit Aufschlag-Stats
STAT_EWM_ALPHA = 0.15        # Gewicht des jüngsten Matches im Kurzzeit-Mittel
MIN_OPP_STATS = 3            # so viele Stat-Matches braucht der Gegner für die Gegner-Bereinigung
FORM_WINDOWS = (5, 10, 20)
FORM_HALF_LIFE_DAYS = 60.0
MIN_SLOPE_WEIGHT = 5.0       # ab dieser Summe (p - 0,5)^2 gilt die Steigung Game-Anteil ~ Elo-Erwartung
SET_ELO = (80.0, 5.0, 0.3)   # K im 538-Stil (c, o, s), n = gespielte Sätze
GAME_ELO = (150.0, 5.0, 0.3)  # n = gespielte Matches, Ergebnis = Game-Anteil
MIN_GAMES = 6                # kürzere Matches (frühe Aufgabe) zählen nicht fürs Game-Elo
FAST_K, SLOW_K = 64.0, 16.0
MKT_RATE = 0.3               # Anteil der Lücke zum Marktpreis, den ein bepreistes Match schließt
MKT_CLIP = 0.02
KNOWN_WINDOW = 10            # letzte N Matches für score_known_rate, wie features.FORM_WINDOW

SERVE_FEATURES = ['spw', 'rpw', 'ace_rate', 'df_rate', 'first_in', 'first_won', 'second_won', 'bp_saved', 'bp_conv',
                  'spw_adj', 'rpw_adj', 'spw_surf', 'rpw_surf', 'spw_ewm', 'rpw_ewm', 'stat_matches']
FORM_FEATURES = [f'form_res_{n}' for n in FORM_WINDOWS] + ['form_res_hl', 'game_res_10', 'opp_elo_10']
ELOX_FEATURES = ['elo_set', 'elo_game', 'elo_fast', 'elo_trend']
MARKET_FEATURES = ['mkt_elo', 'mkt_n', 'mkt_days']
# Dasselbe Rating, aber jeder Preis zählt erst ab market_from (predictors.market_release): so, wie er live vorläge
MARKETLAG_FEATURES = ['mkl_elo', 'mkl_n', 'mkl_days']
KNOWN_FEATURES = ['score_known_rate']
GROUP_PLAYER_FEATURES = {'serve': SERVE_FEATURES, 'form': FORM_FEATURES, 'elox': ELOX_FEATURES,
                         'market': MARKET_FEATURES, 'activity': ACTIVITY_FEATURES, 'elop': ELOP_FEATURES,
                         'context': CONTEXT_PLAYER_FEATURES, 'entry': ENTRY_PLAYER_FEATURES,
                         **MATCHUP_PLAYER_FEATURES, **PROFILE_GROUPS, 'recovery': RECOVERY_FEATURES,
                         'known': KNOWN_FEATURES, 'marketlag': MARKETLAG_FEATURES}
# Match-Features: Wahrscheinlichkeiten für A enden auf _a (models.gbdt.swap dreht Spalten auf _a ohne _b-Gegenstück zu
# 1 - p), alles andere ist für beide Seiten gleich (context, entry: src/context.py, #51)
GROUP_MATCH_FEATURES = {'elox': ['elo_set_prob_a'], 'market': ['mkt_prob_a'],
                        'marketlag': ['mkl_prob_a'], 'context': CONTEXT_MATCH_FEATURES,
                        'entry': ENTRY_MATCH_FEATURES, 'elop': ELOP_MATCH_FEATURES}
# Werte des Matches, für A und B gleich (bleiben bei swap stehen); Matchup-Gruppen und Sammelnamen aus matchup.py (#54)
GROUP_SHARED_FEATURES = dict(MATCHUP_SHARED_FEATURES)
GROUP_ALIASES = dict(MATCHUP_ALIASES)

_STAT_KEYS = ('ace', 'df', 'svpt', '1stIn', '1stWon', '2ndWon', 'bpSaved', 'bpFaced')
# Spalten, die update()/values() aus dem Match-Dict lesen, zusätzlich zu features.INPUT_COLUMNS. Sie müssen auch in
# predictors.MODEL_COLUMNS stehen, sonst fallen sie in prepare_matches(columns=...) weg (#80)
STAT_COLUMNS = [f'{side}_{k}' for k in _STAT_KEYS for side in ('w', 'l')]
GROUP_INPUT_COLUMNS = list(dict.fromkeys(STAT_COLUMNS + ['elo2_prob_a', 'elo2_mix_a', 'elo2_mix_b', 'p_market_fair',
                                                            'market_from']
                                         + CONTEXT_INPUT_COLUMNS + MATCHUP_INPUT_COLUMNS))
# Rohspalten, die predictors.MODEL_COLUMNS für die Gruppen behalten muss
RAW_COLUMNS = STAT_COLUMNS + ENTRY_COLUMNS
_NAN = float('nan')
_stat_rows = partial(deque, maxlen=STAT_WINDOW)  # partial statt lambda: der Stand bleibt picklebar


def _num(value, default=0.0):
    try:
        v = float(value)
    except (TypeError, ValueError):
        return default
    return default if math.isnan(v) else v


def _columns(g):
    """Spalten einer Gruppe in Tabellen-Reihenfolge: erst die Match-Features, dann a/b/diff je Spieler-Feature."""
    return GROUP_MATCH_FEATURES.get(g, []) + GROUP_SHARED_FEATURES.get(g, []) + [f'{f}_{x}' for f in GROUP_PLAYER_FEATURES[g] for x in ('a', 'b', 'diff')]


GROUPS = {g: _columns(g) for g in GROUP_PLAYER_FEATURES}


def normalize_groups(groups):
    """Gruppen ohne Doppelte in der Reihenfolge von GROUPS, Sammelnamen ('matchup') aufgelöst. Unbekannte -> ValueError."""
    groups = [g.strip() for g in (groups or ()) if g and g.strip()]
    groups = [x for g in groups for x in GROUP_ALIASES.get(g, (g,))]
    unknown = [g for g in groups if g not in GROUPS]
    if unknown:
        raise ValueError(f"Unbekannte Feature-Gruppe {', '.join(unknown)} (bekannt: {', '.join(GROUPS)})")
    return tuple(g for g in GROUPS if g in groups)


def group_columns(groups):
    """Spalten der Gruppen in fester Reihenfolge."""
    return [c for g in normalize_groups(groups) for c in GROUPS[g]]


# Gruppen im Standard-gbdt je Tour (#47, Dev 2021–2024, Quartals-Refit, Block-Bootstrap). Punkte 1 bis 4 der
# Annahmeregel erfüllt: ATP elox und serve.elox (serve allein verworfen, ITF signifikant schlechter; form verworfen),
# WTA serve, elox und serve.elox (form verworfen). Punkt 5 (live verfügbar) ist offen: serve liest Aufschlag-Stats,
# elox den Score, und beide fehlen live seit dem Sackmann-Ende zum Teil (docs/DETAILS.md, „Standardmodell je Tour“,
# Prüfung mit --mask-scores/--mask-stats). ATP bekommt serve + elox nach der geschriebenen Annahmeregel; die nach der
# Messung vorgeschlagene Kombinationsregel hat Daniel abgelehnt (docs/ROADMAP.md, Entscheidungen, 18.12.2026).
# Punkt 5, Maskenlauf vom 19.12.2026 (Scores und Stats maskiert wie live): WTA serve + elox besteht, ATP nicht
# (serve + elox und elox allein: Haupttour ohne signifikanten Gewinn, ITF signifikant schlechter). ATP fällt deshalb
# nach der vorab geschriebenen Regel (ROADMAP, 18.12.2026, Punkt c) auf das Modell ohne Gruppen zurück.
# Kombination M2 (#68, Kaggle, Dev 2021–2024, Quartals-Refit, ATP mit Live-Masken wie oben): Gegen diese Basis
# angenommen sind ATP activity + context + speed mit Historie ab 2005 (Haupttour -0,0032 [-0,0051, -0,0014], 13/16;
# die Gruppen ohne Historie und jede Gruppe einzeln verworfen) und WTA serve + elox + activity mit Historie ab 2005
# (-0,0047 [-0,0066, -0,0028], 15/16; maskiert wie live -0,0043 [-0,0059, -0,0026], 15/16). lefty und venue obendrauf auf beiden Touren verworfen.
# Eine Änderung hier ist eine Modelländerung: messen nach docs/EXPERIMENTS.md und das Live-Modell neu trainieren.
DEFAULT_GROUPS = {'atp': ('activity', 'context', 'speed'), 'wta': ('serve', 'elox', 'activity')}
# Erstes Jahr der Vorgeschichte des Standard-gbdt je Tour (Rezept history=<jahr>, src/history.py, #53): Ratings und
# Feature-Historien laufen ab diesem Jahr, trainiert wird weiter ab config.data_years_start. Gemessen mit der
# Kombination oben (#68). Der Live-Pfad führt einen Stand für alle Touren, die Jahre müssen deshalb gleich sein.
DEFAULT_HISTORY = {'atp': 2005, 'wta': 2005}
# Was ein Match ohne Spielstand in Form und Müdigkeit einträgt, je Tour (features.SCORE_GAPS, #42). Gilt für Backtest,
# Live-Training und den Live-Stand in predict.py. Gemessen am 27.12.2026 und 02.01.2027 (docs/EXPERIMENTS.md)
DEFAULT_GAPS = {'atp': 'typical', 'wta': 'half'}


def default_groups(tour):
    """Gruppen des Standard-gbdt einer Tour; ohne Tour (None) keine, unbekannte Tour -> ValueError."""
    if tour is None:
        return ()
    if tour not in DEFAULT_GROUPS:
        raise ValueError(f"Keine Standardgruppen für Tour {tour!r} (bekannt: {', '.join(DEFAULT_GROUPS)})")
    return normalize_groups(DEFAULT_GROUPS[tour])


def default_history(tour):
    """Erstes Jahr der Vorgeschichte des Standard-gbdt einer Tour (DEFAULT_HISTORY), unbekannte Tour -> ValueError."""
    if tour not in DEFAULT_HISTORY:
        raise ValueError(f"Keine Standard-Historie für Tour {tour!r} (bekannt: {', '.join(DEFAULT_HISTORY)})")
    return DEFAULT_HISTORY[tour]


def default_gaps(tour):
    """Umgang mit fehlenden Spielständen im Standard-gbdt einer Tour (DEFAULT_GAPS), unbekannte Tour -> ValueError."""
    if tour not in DEFAULT_GAPS:
        raise ValueError(f"Keine Standardart für fehlende Spielstände für Tour {tour!r} (bekannt: {', '.join(DEFAULT_GAPS)})")
    return DEFAULT_GAPS[tour]


def live_history():
    """Erstes Jahr, ab dem der Live-Pfad (predict.py) den Stand aller Touren aufbaut: für alle Touren dasselbe."""
    years = set(DEFAULT_HISTORY.values())
    if len(years) != 1:
        raise ValueError(f"DEFAULT_HISTORY {DEFAULT_HISTORY}: Der Live-Pfad führt einen Stand für alle Touren und "
                         f"braucht dasselbe Jahr für alle")
    return years.pop()


def live_groups():
    """Gruppen, deren Stand der Live-Pfad (predict.py) für alle Touren mitführt: die Vereinigung der Standardgruppen."""
    return normalize_groups([g for groups in DEFAULT_GROUPS.values() for g in groups])


class _Extra:
    __slots__ = ('stats', 'surf_stats', 'spw_ewm', 'rpw_ewm', 'form', 'elo_set', 'n_sets', 'elo_game', 'elo_fast',
                 'elo_slow', 'n', 'mkt', 'mkt_n', 'mkt_date', 'known')

    def __init__(self):
        self.stats = deque(maxlen=STAT_WINDOW)        # je Match mit Stats ein Tupel, siehe _stat_tuple
        self.surf_stats = defaultdict(_stat_rows)     # Untergrund -> die ersten vier Werte des Tupels
        self.spw_ewm = self.rpw_ewm = _NAN
        self.form = deque(maxlen=max(FORM_WINDOWS))   # (Datum, Ergebnis - Erwartung, Game-Rest, Elo2 des Gegners)
        self.elo_set = self.elo_game = self.elo_fast = self.elo_slow = self.mkt = 1500.0
        self.n_sets = self.n = self.mkt_n = 0
        self.mkt_date = None
        self.known = deque(maxlen=KNOWN_WINDOW)       # Spielstand bekannt?


def _ratio(num, den):
    return num / den if den > 0 else _NAN


def _nanmean(values):
    values = [v for v in values if v == v]
    return sum(values) / len(values) if values else _NAN


def _unit(v):
    return min(max(v, 0.0), 1.0)


def _side_stats(m, prefix):
    """Aufschlag-Stats einer Seite ('w' oder 'l') als Dict, None ohne Aufschlagpunkte."""
    v = {k: _num(m.get(f'{prefix}_{k}')) for k in _STAT_KEYS}
    return v if v['svpt'] > 0 else None


def _pooled(rows):
    """(Aufschlagpunkte gewonnen, Returnpunkte gewonnen) als Anteil über mehrere Matches, Punkte zusammengezählt."""
    return (_ratio(sum(r[1] for r in rows), sum(r[0] for r in rows)),
            _ratio(sum(r[3] for r in rows), sum(r[2] for r in rows)))


def _prior(x):
    """(spw, rpw) eines Spielers vor dem Match, NaN mit weniger als MIN_OPP_STATS Stat-Matches."""
    return _pooled(x.stats) if len(x.stats) >= MIN_OPP_STATS else (_NAN, _NAN)


def _stat_tuple(own, opp, opp_prior):
    """
    Ein Match aus Sicht eines Spielers: (Aufschlagpunkte, gewonnen, Returnpunkte, gewonnen, Asse, Doppelfehler,
    1. Aufschlag drin, 1. gewonnen, 2. gespielt, 2. gewonnen, Breakbälle gegen sich, abgewehrt, Breakchancen, genutzt,
    spw_adj, rpw_adj). opp_prior: (spw, rpw) des Gegners VOR dem Match. spw_adj ist der eigene Aufschlagwert minus
    das, was der Gegner sonst zulässt (1 - sein rpw), rpw_adj entsprechend.
    """
    sv_won = min(own['1stWon'] + own['2ndWon'], own['svpt'])
    rt_won = max(opp['svpt'] - opp['1stWon'] - opp['2ndWon'], 0.0)
    opp_spw, opp_rpw = opp_prior
    return (own['svpt'], sv_won, opp['svpt'], rt_won, own['ace'], own['df'], own['1stIn'], own['1stWon'],
            max(own['svpt'] - own['1stIn'], 0.0), own['2ndWon'], own['bpFaced'], own['bpSaved'], opp['bpFaced'],
            max(opp['bpFaced'] - opp['bpSaved'], 0.0),
            sv_won / own['svpt'] - (1 - opp_rpw), rt_won / opp['svpt'] - (1 - opp_spw))


def _serve_values(x, surface):
    rows = list(x.stats)
    if not rows:
        return [_NAN] * (len(SERVE_FEATURES) - 1) + [0]
    t = [sum(c) for c in zip(*(r[:14] for r in rows))]
    spw_surf, rpw_surf = _pooled(x.surf_stats[surface]) if surface else (_NAN, _NAN)
    return [_ratio(t[1], t[0]), _ratio(t[3], t[2]), _ratio(t[4], t[0]), _ratio(t[5], t[0]), _ratio(t[6], t[0]),
            _ratio(t[7], t[6]), _ratio(t[9], t[8]), _ratio(t[11], t[10]), _ratio(t[13], t[12]),
            _nanmean([r[14] for r in rows]), _nanmean([r[15] for r in rows]), spw_surf, rpw_surf,
            x.spw_ewm, x.rpw_ewm, len(rows)]


def _form_values(x, date):
    rows = list(x.form)
    out = [_nanmean([r[1] for r in rows[-n:]]) for n in FORM_WINDOWS]
    num = den = 0.0
    for d, res, _, _ in rows:
        if res == res:
            w = 0.5 ** (max((date - d).days, 0) / FORM_HALF_LIFE_DAYS)
            num, den = num + w * res, den + w
    return out + [num / den if den > 0 else _NAN, _nanmean([r[2] for r in rows[-10:]]),
                  _nanmean([r[3] for r in rows[-10:]])]


def _elox_values(x):
    return [x.elo_set, x.elo_game, x.elo_fast, x.elo_fast - x.elo_slow]


def _market_values(x, date):
    if not x.mkt_n:
        return [_NAN, 0, _NAN]
    return [x.mkt, x.mkt_n, (date - x.mkt_date).days]


def match_prob(q, best_of):
    """Siegwahrscheinlichkeit im Match aus der Satz-Wahrscheinlichkeit q (Best-of-3 oder Best-of-5)."""
    return q ** 3 * (6 * q ** 2 - 15 * q + 10) if best_of == 5 else q ** 2 * (3 - 2 * q)


def _set_done(gw, gl):
    return {gw, gl} == {0, 1} or _set_finished(gw, gl)  # 1:0 ist der Match-Tiebreak


def _market_prob(xa, xb):
    return expected(xa.mkt, xb.mkt) if xa.mkt_n and xb.mkt_n else _NAN


class DelayedMarket:
    """
    Markt-Rating, in das ein Schlusskurs erst ab m['market_from'] einfließt (#49). Bis dahin wartet er in einer
    Schlange. Ohne market_from (Datum unbekannt) zählt der Preis nie.
    """

    def __init__(self):
        self.players = defaultdict(_Extra)  # (Tour, Name) -> Stand, nur mkt, mkt_n, mkt_date
        self.queue = []                     # (market_from, laufende Nummer, Tour, A, B, Preis, Matchdatum)
        self.count = 0

    def values(self, tour, a, b, date):
        while self.queue and self.queue[0][0] <= date:
            _, _, t, pa, pb, price, played = heapq.heappop(self.queue)
            GroupState._market({'p_market_fair': price}, self.players[(t, pa)], self.players[(t, pb)], played)
        xa, xb = self.players[(tour, a)], self.players[(tour, b)]
        return _market_prob(xa, xb), _market_values(xa, date), _market_values(xb, date)

    def update(self, m, tour, a, b, date):
        price, known_from = _num(m.get('p_market_fair'), _NAN), m.get('market_from')
        if price != price or known_from is None or known_from != known_from:
            return
        heapq.heappush(self.queue, (known_from, self.count, tour, a, b, price, date))
        self.count += 1


class GroupState:
    """
    Stand aller Spieler für die angeforderten Gruppen, pro Tour getrennt.
    values(...) -> Liste in der Reihenfolge von self.columns, update(...) schreibt ein gespieltes Match ein.
    """

    def __init__(self, groups):
        self.groups = normalize_groups(groups)
        self.columns = group_columns(self.groups)
        self.players = defaultdict(_Extra)  # (Tour, Name) -> Stand
        self.slope = {}                     # Tour -> [Summe x*y, Summe x*x] für Game-Anteil ~ Elo-Erwartung
        # Pausen und Comeback (#48, activity.py)
        self.act = ActivityState(self.groups) if {'activity', 'elop'} & set(self.groups) else None
        self.context = ContextState() if {'context', 'entry'} & set(self.groups) else None

        mu = [g for g in self.groups if g in MATCHUP_PLAYER_FEATURES]
        self.matchup = MatchupState(mu) if mu else None
        self.style = StyleState() if PROFILE_GROUPS.keys() & set(self.groups) else None
        self.recovery = RecoveryState() if 'recovery' in self.groups else None
        self.delayed = DelayedMarket() if 'marketlag' in self.groups else None

    def values(self, tour, a, b, date, surface, best_of, m=None):
        """
        m: Match-Dict, nur context, entry und die Matchup-Gruppen lesen daraus (Runde, Turnier, Setzung, Entry,
        Rang-Punkte, label; Turniername, Hand, Halle).
        """
        xa, xb = self.players[(tour, a)], self.players[(tour, b)]
        out = []
        for g in self.groups:
            if g in MATCHUP_PLAYER_FEATURES:
                shared, va, vb = self.matchup.values(g, tour, a, b, m or {}, date, surface)
                out += shared
            elif g in PROFILE_GROUPS:
                va, vb = self.style.values(g, tour, a, b, date)
            elif g == 'recovery':
                va, vb = self.recovery.values(tour, a, b, date)
            elif g == 'serve':
                va, vb = _serve_values(xa, surface), _serve_values(xb, surface)
            elif g == 'form':
                va, vb = _form_values(xa, date), _form_values(xb, date)
            elif g == 'elox':
                out.append(match_prob(expected(xa.elo_set, xb.elo_set), best_of))
                va, vb = _elox_values(xa), _elox_values(xb)
            elif g in ('context', 'entry'):
                m = m or {}
                vm, va, vb = (self.context.context_values(m, tour, a, b, best_of) if g == 'context' else
                              self.context.entry_values(m, int(_num(m.get('label'), 1)) == 1))
                out += vm
            elif g == 'market':
                out.append(_market_prob(xa, xb))
                va, vb = _market_values(xa, date), _market_values(xb, date)
            elif g == 'marketlag':
                prob, va, vb = self.delayed.values(tour, a, b, date)
                out.append(prob)
            elif g == 'activity':
                va, vb = self.act.activity(tour, a, b, date)
            elif g == 'known':
                va, vb = [_nanmean(xa.known)], [_nanmean(xb.known)]
            else:  # elop
                prob, va, vb = self.act.elop(tour, a, b, date, surface, best_of)
                out.append(prob)
            for p, q in zip(va, vb):
                out += [p, q, p - q]
        return out

    def update(self, m, tour, a, b, a_won, date, surface, score, retired):
        """m: Match-Dict (Spalten von prepare_matches). score: geparster Spielstand aus Sicht des Siegers."""
        xa, xb = self.players[(tour, a)], self.players[(tour, b)]
        xw, xl = (xa, xb) if a_won else (xb, xa)
        if 'serve' in self.groups:
            self._serve(m, xw, xl, surface)
        if 'form' in self.groups:
            self._form(m, tour, xa, xb, a_won, date, score, retired)
        if 'elox' in self.groups:
            self._elox(xw, xl, score)
        if 'market' in self.groups:
            self._market(m, xa, xb, date)
        if self.delayed is not None:
            self.delayed.update(m, tour, a, b, date)
        if 'known' in self.groups:
            xa.known.append(int(score.valid))
            xb.known.append(int(score.valid))
        if self.act is not None:
            self.act.update(m, tour, a, b, a_won, date, surface, retired)
        if self.context is not None:
            self.context.update(m, tour, a, b, a_won, date, int(_num(m.get('best_of'), 3)) or 3)
        if self.matchup is not None:
            self.matchup.update(m, tour, a, b, a_won, date, surface)
        if self.style is not None or self.recovery is not None:
            winner, loser = (a, b) if a_won else (b, a)
            p_a = _num(m.get('elo2_prob_a'), _NAN)
            residual = 1 - p_a if a_won else p_a
            sw, sl = service(m, 'w'), service(m, 'l')
            if self.style is not None:
                self.style.update(tour, winner, loser, date, residual, sw, sl, retired)
            if self.recovery is not None:
                self.recovery.update(tour, winner, loser, date, residual, sw, sl, m.get('round'))

    def walkover(self, tour, a, b, a_won, date):
        """W/O: kein gespieltes Match, nur 'activity' merkt sich, wer es abgegeben hat (features.FeatureBuilder.update)."""
        if self.act is not None:
            self.act.walkover(tour, a, b, a_won, date)

    @staticmethod
    def _serve(m, xw, xl, surface):
        sw, sl = _side_stats(m, 'w'), _side_stats(m, 'l')
        if sw is None or sl is None:
            return
        prior_w, prior_l = _prior(xw), _prior(xl)  # beide vor dem Einschreiben
        for x, t in ((xw, _stat_tuple(sw, sl, prior_l)), (xl, _stat_tuple(sl, sw, prior_w))):
            x.stats.append(t)
            if surface:
                x.surf_stats[surface].append(t[:4])
            spw, rpw = _unit(t[1] / t[0]), _unit(t[3] / t[2])
            first = x.spw_ewm != x.spw_ewm
            x.spw_ewm = spw if first else (1 - STAT_EWM_ALPHA) * x.spw_ewm + STAT_EWM_ALPHA * spw
            x.rpw_ewm = rpw if first else (1 - STAT_EWM_ALPHA) * x.rpw_ewm + STAT_EWM_ALPHA * rpw

    def _form(self, m, tour, xa, xb, a_won, date, score, retired):
        p_a = _num(m.get('elo2_prob_a'), _NAN)
        res_a = (1.0 if a_won else 0.0) - p_a
        game_a = _NAN
        if p_a == p_a and score.valid and not retired:
            # Erwarteter Game-Anteil = 0,5 + Steigung * (p - 0,5); die Steigung kommt nur aus früheren Matches
            x, y = p_a - 0.5, score.game_share(a_won) - 0.5
            sums = self.slope.setdefault(tour, [0.0, 0.0])
            if sums[1] >= MIN_SLOPE_WEIGHT:
                game_a = y - sums[0] / sums[1] * x
            sums[0] += x * y
            sums[1] += x * x
        xa.form.append((date, res_a, game_a, _num(m.get('elo2_mix_b'), _NAN)))
        xb.form.append((date, -res_a, -game_a, _num(m.get('elo2_mix_a'), _NAN)))

    @staticmethod
    def _elox(xw, xl, score):
        if score.valid:
            for gw, gl, _ in score.sets:
                if gw == gl or not _set_done(gw, gl):
                    continue
                hi, lo = (xw, xl) if gw > gl else (xl, xw)
                delta = 1 - expected(hi.elo_set, lo.elo_set)
                k_hi, k_lo = k_538(hi.n_sets, *SET_ELO), k_538(lo.n_sets, *SET_ELO)
                hi.elo_set += k_hi * delta
                lo.elo_set -= k_lo * delta
                hi.n_sets += 1
                lo.n_sets += 1
            if score.games_w + score.games_l >= MIN_GAMES:
                delta = score.game_share(True) - expected(xw.elo_game, xl.elo_game)
                k_w, k_l = k_538(xw.n, *GAME_ELO), k_538(xl.n, *GAME_ELO)
                xw.elo_game += k_w * delta
                xl.elo_game -= k_l * delta
        fast = FAST_K * (1 - expected(xw.elo_fast, xl.elo_fast))
        slow = SLOW_K * (1 - expected(xw.elo_slow, xl.elo_slow))
        xw.elo_fast, xl.elo_fast = xw.elo_fast + fast, xl.elo_fast - fast
        xw.elo_slow, xl.elo_slow = xw.elo_slow + slow, xl.elo_slow - slow
        xw.n += 1
        xl.n += 1

    @staticmethod
    def _market(m, xa, xb, date):
        """
        Rating aus Marktpreisen: Nach einem bepreisten Match rückt die Rating-Differenz ein Stück an die Differenz,
        die der faire Schlusskurs bedeutet. Wer weniger bepreiste Matches hat, bewegt sich stärker; ein Neuling
        übernimmt die Lücke fast ganz.
        """
        p = _num(m.get('p_market_fair'), _NAN)
        if p != p:
            return
        p = min(max(p, MKT_CLIP), 1 - MKT_CLIP)
        gap = 400 * math.log10(p / (1 - p)) - (xa.mkt - xb.mkt)
        w_a, w_b = 1 / (xa.mkt_n + 1), 1 / (xb.mkt_n + 1)
        step = max(MKT_RATE, w_a, w_b) * gap / (w_a + w_b)
        xa.mkt += step * w_a
        xb.mkt -= step * w_b
        for x in (xa, xb):
            x.mkt_n += 1
            x.mkt_date = date
