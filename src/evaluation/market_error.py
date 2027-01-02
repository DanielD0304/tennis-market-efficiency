"""
Marktfehler direkt lernen (#162): Wissen die vorhandenen Merkmale etwas, das im Pinnacle-Schlusskurs noch fehlt?

    python -m src.evaluation.market_error --build live --tour atp     # Tabelle mit Live-Lücken ab 2021
    python -m src.evaluation.market_error --build voll --tour atp     # dieselbe Tabelle ohne Lücken (Vergleich)
    python -m src.evaluation.market_error --issue 162                 # auswerten, Log und CSV schreiben

Modell je Tour: p = sigmoid(logit(p_Markt) + Z·w). Der faire Schlusskurs steht als fester Logit im Modell, die Merkmale
können ihn nur korrigieren. Ohne Konstante und nur mit _diff-Spalten ist die Korrektur für A und B spiegelgleich.
Alle Einstellungen unten sind vorab in #162 festgelegt. Eine Änderung hier ist ein neues Experiment.

Es entscheidet nur DECISIVE (ATP mit Live-Lücken), alles andere ist Vergleich. Das Dev-Fenster war für diese Hypothese
schon vor #162 angesehen (dort dokumentiert), ein Bestehen wäre also eine Hürde und keine unabhängige Bestätigung. Der
Schlusskurs steht erst kurz vor dem Match fest, ein Vorteil wäre damit noch nicht handelbar (#49, #64).

Preisquelle, Level und Zeitraum stehen in einem Setup. HAUPTTOUR ist der Lauf aus #162, UNTERBAU der aus #195
(Challenger und ITF mit dem Schlusskurs von Valuebetennis, Auswertung in market_error_lower.py).
"""
import argparse
import os
import time
from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd

from ..data_loader import records
from ..feature_groups import GROUP_INPUT_COLUMNS, default_history, group_columns
from ..features import INPUT_COLUMNS, FeatureBuilder
from ..models.gbdt import ELO2_FEATURES, FEATURES, _elo2_column
from ..sources.common import ROUND_ORDER
from . import metrics
from .backtest import TOURS
from .experiment import DEV, REPO_ROOT, append_log, apply_masks, decide, git_commit, log_rows, update_doc
from .memprofile import peak_text
from .predictors import fit_logistic, logit, sigmoid

GROUPS = ('serve', 'form', 'elox', 'activity', 'context', 'speed', 'lefty', 'venue', 'style', 'recovery')
COLUMNS = [c for c in FEATURES + group_columns(GROUPS) if c.endswith('_diff')]
L2 = 3000.0
CLIP = 5.0
TRAIN_START = 2013         # ab hier sind die Pinnacle-Preise der Haupttour vollständig
SUSPICIOUS_DAYS = 21
N_BOOT = 2000
# Scores und Stats, die live fehlen (#68, #127), ab Beginn des Dev-Fensters
MASKS = {'atp': ({'itf': 1.0, 'challenger': 0.37}, {'itf': 1.0, 'challenger': 0.37, 'main': 0.14}),
         'wta': ({'itf': 1.0, 'main': 0.42}, {'itf': 1.0, 'main': 0.42})}
# Lesen Halle oder Freiluft des Matches selbst, live unbekannt (#74)
COURT_COLUMNS = ['cond_res_diff']
KINDS = ('live', 'voll')
DECISIVE = ('atp', 'live')
VARIANT = 'marktfehler'
BASIS = 'Markt (Pinnacle fair, Schlusskurs)'
META = ['match_id', 'date', 'tour', 'level', 'tourney_name', 'player_a', 'player_b', 'label', 'status', 'market_source']
TABLE_PATH = os.path.join('data', 'eval', 'market_error_{tour}_{kind}.parquet')
CSV_PATH = os.path.join(REPO_ROOT, 'docs', 'experiments', 'market-error-162.csv')
SKEW = 'schieflage'        # nur b·z·|z|, ohne Merkmale


@dataclass(frozen=True)
class Setup:
    """Stichprobe und Training eines Laufs. Die Vorgaben sind der Lauf aus #162."""
    levels: tuple = ('main',)
    source: str = 'ps'               # market_source; 'vbt' hängt den Preis von Valuebetennis an (vbt_prices.py)
    start: str = f'{TRAIN_START}-01-01'
    last_year: int = DEV[1]
    skew: bool = False               # Schieflage-Term b·z·|z| mitfitten und allein als Vergleich ausgeben
    gap_days: int = 0                # so viele Tage vor dem Quartal endet das Training
    jump_until: str = None           # bis hier fallen Trainingszeilen mit Preissprung über MAX_JUMP weg
    path: str = None                 # eigener Ort der Merkmalstabelle, sonst TABLE_PATH

    def table_path(self, tour, kind):
        return (self.path or TABLE_PATH).format(tour=tour, kind=kind)


MAX_JUMP = 0.10
HAUPTTOUR = Setup()
UNTERBAU = Setup(levels=('challenger', 'itf'), source='vbt', start='2022-03-01', last_year=2026, skew=True,
                 gap_days=14, jump_until='2022-12-31',
                 path=os.path.join('data', 'eval', 'market_error_lower_{tour}_{kind}.parquet'))
SETUPS = {'haupttour': HAUPTTOUR, 'unterbau': UNTERBAU}


# ------------------------------------------------------------------ Tabelle

def in_sample(matches, setup=HAUPTTOUR):
    """Gespielte Matches der Level des Setups mit dessen Preisquelle ab dessen Start."""
    return (matches['level'].isin(setup.levels) & matches['market_source'].eq(setup.source)
            & matches['status'].ne('W/O') & matches['date'].ge(setup.start)).to_numpy()


def suspicious(matches, sample):
    """
    Matches der Stichprobe, deren Merkmale schon etwas Späteres gesehen haben könnten: In der Reihenfolge steht davor
    (höchstens SUSPICIOUS_DAYS) für einen der Spieler dieselbe Begegnung noch einmal, eine spätere Runde desselben
    Turniers oder ein Match eines später gestarteten Turniers. -> bool je Zeile von matches (chronologisch sortiert).
    """
    n = len(matches)
    day = matches['date'].to_numpy('datetime64[D]').astype(np.int64)
    start = pd.to_datetime(matches['tourney_date'].astype(str).str[:8], format='%Y%m%d',
                           errors='coerce').to_numpy('datetime64[D]')
    rank = matches['round'].map(ROUND_ORDER).to_numpy(float)
    name = pd.factorize(matches['tourney_name'])[0]
    ids = matches['tourney_id'].astype(object).where(matches['tourney_id'].notna(), '').astype(str)
    tid = pd.factorize(ids.where(ids.str.strip().ne('')))[0]  # fehlt -> -1
    codes = pd.factorize(np.concatenate([matches['player_a'].to_numpy(object), matches['player_b'].to_numpy(object)]))[0]
    player, opponent = codes, np.concatenate([codes[n:], codes[:n]])
    row = np.tile(np.arange(n), 2)
    order = np.lexsort((row, player))
    out = np.zeros(n, bool)
    for i in np.flatnonzero(sample[row[order]]):
        here = order[i]
        a = row[here]
        for j in range(i - 1, -1, -1):
            there = order[j]
            b = row[there]
            if player[there] != player[here] or day[a] - day[b] > SUSPICIOUS_DAYS:
                break
            same = (name[a] == name[b] and name[a] >= 0) or (tid[a] == tid[b] and tid[a] >= 0)
            if (opponent[there] == opponent[here] and (same or start[a] == start[b])) \
                    or (same and rank[b] > rank[a]) or (not same and start[b] > start[a]):
                out[a] = True
                break
    return out


def build(matches, live, setup=HAUPTTOUR):
    """
    Merkmale der Stichprobe, je Zeile aus dem Stand VOR dem Match. Der Stand läuft über alle Matches aller Level, die
    Zeilen entstehen nur für die Stichprobe (sonst passt die Tabelle mit allen Gruppen nicht in den Speicher).
    live: COURT_COLUMNS ab dem Dev-Fenster leeren. Score- und Stat-Lücken stecken schon in matches (apply_masks).
    """
    sample = in_sample(matches, setup)
    builder = FeatureBuilder(GROUPS)
    from_builder = [c for c in COLUMNS if c not in ELO2_FEATURES]
    values = np.empty((int(sample.sum()), len(from_builder)))
    k = 0
    for wanted, m in zip(sample, records(matches, list(dict.fromkeys(INPUT_COLUMNS + GROUP_INPUT_COLUMNS)))):
        if wanted:
            row = builder.row(m)  # erst die Zeile aus dem Stand VOR dem Match ...
            values[k] = [row[c] for c in from_builder]
            k += 1
        builder.update(m)         # ... dann fließt das Ergebnis ein
    frame = matches.loc[sample, META].reset_index(drop=True)
    frame['p_market'] = matches.loc[sample, 'p_market_fair'].to_numpy()
    if 'p_open' in matches:
        frame['p_open'] = matches.loc[sample, 'p_open'].to_numpy()
    frame['suspicious'] = suspicious(matches, sample)[sample]
    x = pd.DataFrame(values, columns=from_builder)
    for c in set(COLUMNS) & set(ELO2_FEATURES):
        x[c] = _elo2_column(matches, c)[sample]
    if live:
        x.loc[frame['date'].dt.year.ge(DEV[0]), COURT_COLUMNS] = np.nan
    return pd.concat([frame, x[COLUMNS]], axis=1)


def load(tour, live, setup=HAUPTTOUR):
    """Rohdaten bis zum letzten Jahr des Setups mit der Vorgeschichte des Standardmodells, auf Wunsch mit Live-Lücken."""
    from ..config import default_config
    from ..history import Recipe, load_recipes
    recipe = Recipe(history=default_history(tour))
    prices = []

    def transform(raw):
        if setup.source == 'vbt':  # vor den Lücken, die Verknüpfung nutzt den Spielstand
            from .vbt_prices import load_prices
            prices.append(load_prices(raw, tour))
        return apply_masks(raw, *MASKS[tour], DEV[0]) if live else raw

    matches = load_recipes(tour, [recipe], default_config.data_years_start, setup.last_year, transform=transform)[recipe]
    stamp = matches.attrs['daten']
    if prices:
        from .vbt_prices import attach, stand
        matches = attach(matches, prices[0])
        stamp += f' | {stand()}'
    matches = matches[matches['date'].dt.year.le(setup.last_year)].reset_index(drop=True)
    matches.attrs['daten'] = stamp
    return matches


# ------------------------------------------------------------------ Modell

def _skew(frame):
    """z·|z| mit z = Logit des Preises: positives Gewicht rückt Favoriten nach oben. Kippt mit A/B das Vorzeichen."""
    z = logit(frame['p_market'])
    return (z * np.abs(z))[:, None]


def correction(train, test, skew=False):
    """Korrektur des Markt-Logits für test, gefittet auf train. skew: mit dem Term b·z·|z|, b ohne Strafe."""
    x, z = train[COLUMNS].to_numpy(float), test[COLUMNS].to_numpy(float)
    scale = pd.DataFrame(x).std(ddof=0).to_numpy()
    scale = np.where(scale > 0, scale, 1.0)  # Merkmal fehlt im Training ganz oder ist konstant
    x, z = [np.clip(np.nan_to_num(v / scale), -CLIP, CLIP) for v in (x, z)]
    l2 = L2
    if skew:
        x, z = np.hstack([_skew(train), x]), np.hstack([_skew(test), z])
        l2 = np.r_[0.0, np.full(len(COLUMNS), L2)]
    return z @ fit_logistic(x, train['label'], l2=l2, offset=logit(train['p_market']))


def skew_correction(train, test):
    """Nur die Schieflage des Preises, ohne ein einziges Merkmal."""
    return _skew(test) @ fit_logistic(_skew(train), train['label'], l2=0.0, offset=logit(train['p_market']))


def training_rows(frame, quarter, setup=HAUPTTOUR):
    """Matches vor dem Quartal, abzüglich Abstand und (bis jump_until) Zeilen mit Preissprung."""
    keep = frame['date'] < quarter - pd.Timedelta(days=setup.gap_days)
    if setup.jump_until:
        keep &= ~(frame['date'].le(setup.jump_until) & (frame['p_market'] - frame['p_open']).abs().gt(MAX_JUMP))
    return frame[keep]


def walk(frame, start=DEV[0], end=DEV[1], setup=HAUPTTOUR):
    """
    Quartalsweise: Fit auf allen Matches vor dem Quartal, Vorhersage p_<VARIANT> für das Quartal, mit setup.skew dazu
    p_<SKEW>.
    """
    parts = []
    for q in pd.date_range(f'{start}-01-01', f'{end}-12-31', freq='QS'):
        train = training_rows(frame, q, setup)
        test = frame[(frame['date'] >= q) & (frame['date'] < q + pd.DateOffset(months=3))]
        if test.empty:
            continue
        assert not train.empty and train['date'].max() < test['date'].min(), "Training reicht in das Testfenster"
        z = logit(test['p_market'])
        new = {f'p_{VARIANT}': sigmoid(z + correction(train, test, setup.skew))}
        if setup.skew:
            new[f'p_{SKEW}'] = sigmoid(z + skew_correction(train, test))
        parts.append(test.assign(**new))
    return pd.concat(parts, ignore_index=True)


# ------------------------------------------------------------------ Auswertung

def compare(predictions, **kwargs):
    return metrics.compare_to_base(predictions, ['market', VARIANT], base='market', levels=('main',),
                                   **{'n_boot': N_BOOT, **kwargs})


def details(frame, clean):
    """Vergleiche ohne Einfluss auf die Entscheidung (#162): Jahre, beendete Matches, player_week, alle Zeilen."""
    cuts = [('Gesamt', clean, {})]
    cuts += [(str(y), g, {}) for y, g in clean.groupby(clean['date'].dt.year)]
    cuts += [('nur beendete Matches', clean[clean['status'].eq('completed')], {}),
             ('KI player_week', clean, {'cluster': 'player_week'}),
             ('mit verdächtigen Zeilen', walk(frame), {})]
    rows = []
    for label, part, kwargs in cuts:
        t = compare(part, **kwargs)
        rows.append({'schnitt': label, **t[t['scope'].eq('main')].iloc[0].drop(['scope', 'model']).to_dict()})
    return pd.DataFrame(rows)


def evaluate(frame, tour, kind):
    """-> (Tabelle von compare_to_base, (Entscheidung, Gründe), Einzelvergleiche)."""
    clean = walk(frame[~frame['suspicious']])
    table = compare(clean)
    decision, failed = decide(table, VARIANT)
    if (tour, kind) != DECISIVE:
        decision = 'Vergleich, keine Entscheidung'
    extra = details(frame, clean)
    extra.insert(0, 'luecken', kind)
    extra.insert(0, 'tour', tour)
    return table, (decision, failed), extra


def save(frame, path, **attrs):
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    frame.attrs = attrs
    frame.to_parquet(path)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--build', choices=KINDS, help="Nur die Merkmalstabelle bauen (mit oder ohne Live-Lücken)")
    ap.add_argument('--tour', choices=TOURS, help="Für --build")
    ap.add_argument('--setup', choices=SETUPS, default='haupttour', help="haupttour (#162) oder unterbau (#195)")
    ap.add_argument('--issue', type=int, help="Auswerten und unter diesem Issue ins Log eintragen")
    args = ap.parse_args(argv)
    if bool(args.build) == bool(args.issue) or bool(args.build) != bool(args.tour):
        ap.error("entweder --build mit --tour oder --issue")
    setup = SETUPS[args.setup]
    commit = git_commit()
    t0, c0 = time.time(), time.process_time()
    if args.build:
        live = args.build == 'live'
        matches = load(args.tour, live, setup)
        frame = build(matches, live, setup)
        path = setup.table_path(args.tour, args.build)
        save(frame, path, commit=commit, daten=matches.attrs['daten'], cpu_s=round(time.process_time() - c0),
             uhr_s=round(time.time() - t0))
        print(f"{path}: {len(frame)} Matches, {len(COLUMNS)} Merkmale, {int(frame['suspicious'].sum())} verdächtig, "
              f"{(time.process_time() - c0) / 60:.1f} CPU-Minuten{peak_text()}")
        return

    if setup is UNTERBAU:
        from .market_error_lower import run
        return run(args.issue, commit)

    # Erst alle vier Tabellen prüfen, dann rechnen und eintragen: ganz oder gar nicht
    frames = {(t, k): pd.read_parquet(TABLE_PATH.format(tour=t, kind=k)) for t in TOURS for k in KINDS}
    for key, frame in frames.items():
        if frame.attrs['commit'] != commit or commit.endswith('+'):
            raise SystemExit(f"{key}: Tabelle aus {frame.attrs['commit']}, Code ist {commit}. Erst committen und neu bauen.")
    rows, extras = [], []
    for (tour, kind), frame in frames.items():
        t1, c1 = time.time(), time.process_time()
        table, decision, extra = evaluate(frame, tour, kind)
        print(f"\n=== {tour.upper()} {kind}: {decision[0]}" + ''.join(f"\n  - {f}" for f in decision[1]))
        print(extra.to_string(index=False, float_format=lambda v: f"{v:+.5f}"))
        note = (f"Live-Lücken: Scores {_spec(MASKS[tour][0])}, Stats {_spec(MASKS[tour][1])}, Platz unbekannt"
                if kind == 'live' else 'ohne Live-Lücken')
        if (tour, kind) == DECISIVE:
            note += f"; Hürde laut #{args.issue}, keine Übernahme"  # auch bei Bestehen, siehe Vorabprotokoll
        meta = {'datum': date.today().isoformat(), 'commit': commit, 'issue': args.issue, 'tour': tour,
                'fenster': f"dev {DEV[0]}–{DEV[1]}", 'refit': 'quarter', 'notiz': note, 'daten': frame.attrs['daten'],
                'basis': BASIS, 'cpu_s': frame.attrs['cpu_s'] + round(time.process_time() - c1),
                'uhr_s': frame.attrs['uhr_s'] + round(time.time() - t1)}
        rows += log_rows(table, [VARIANT], {VARIANT: decision}, meta)
        extras.append(extra)
    append_log(rows)
    update_doc()
    pd.concat(extras).to_csv(CSV_PATH, index=False, float_format='%.6f', lineterminator='\n')
    print(f"\nEingetragen: {len(rows)} Zeilen im Experiment-Log, Einzelvergleiche in {CSV_PATH}")


def _spec(mask):
    return ','.join(f"{k}={v:g}" for k, v in mask.items())


if __name__ == "__main__":
    main()
