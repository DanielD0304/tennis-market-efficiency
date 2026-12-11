"""
Diagnose (#39): Wo verliert ein Modell gegen den Markt?

    python -m src.evaluation.diagnose --predictions data/eval/predictions.parquet --model gbdt
    python -m src.evaluation.diagnose --predictions neu.parquet --compare alt.parquet --model gbdt

Eingabe ist eine Vorhersage-Datei des Backtests (data/eval/predictions.parquet oder eine Kopie davon). Ausgewertet
wird die Stichprobe des Markt-Vergleichs: Haupttour, scharfer Preis (Pinnacle oder Betfair Exchange), kein W/O,
p von Modell und Markt (metrics.common_sample). Je Match ist der Gap der Log Loss des Modells minus der des Markts.

Ausgabe (Markdown, Standard data/eval/diagnose.md), je Tour:
- Gap und Anteil am gesamten Gap nach Schnitten (CUTS): Uneinigkeit |p_modell - p_markt|, Tage seit dem letzten Match
  (Maximum beider Spieler), Matches in den letzten 365 Tagen (Minimum), Karriere-Matches (Minimum), Runde,
  Turnierstufe, Untergrund, Favoriten-Band (p des Markt-Favoriten), Jahr, Marktquelle.
  "Anteil am Gap" ist die Summe der Gaps im Schnitt geteilt durch die Summe aller Gaps; Schnitte, in denen das Modell
  besser ist als der Markt, haben einen negativen Anteil.
- Platt-Steigung des Modells je Tour und Level (alle gespielten Matches mit p, nicht nur die mit Markt): Steigung 1 =
  gut kalibriert, < 1 zu sicher, > 1 zu vorsichtig.
- Die TOP_N Matches mit dem größten Verlust gegen den Markt, mit Daten-Flags (fehlender Rang, wenige Karriere-Matches,
  lange Pause). Viele Flags dort deuten auf Datenfehler statt auf Modellschwächen (#40).
- Mit --compare: dieselben Schnitte als Differenz (Gap dieser Datei minus Gap der anderen) auf den gemeinsamen
  Matches, z.B. nach einer Änderung am Modell oder an den Daten.

Aktivität und Karriere-Matches kommen aus data/matches.csv (alle Level der Tour, nur Matches an früheren Tagen).
Ohne die Datei (--no-history) fehlen diese drei Schnitte.
"""
import argparse
import os

import numpy as np
import pandas as pd

from . import metrics
from .predictors import MISSING_RANK, fit_logistic, logit

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT_PATH = os.path.join(REPO_ROOT, 'data', 'eval', 'diagnose.md')
TOP_N = 50
INF = np.inf

# Schnitt -> (Spalte, Grenzen oder None für Kategorien)
CUTS = {
    'Uneinigkeit |p_modell − p_markt|': ('disagreement', [0, 0.03, 0.06, 0.10, 0.15, 1.0001]),
    'Tage seit dem letzten Match (Maximum beider)': ('rest_days', [0, 7, 14, 30, 90, INF]),
    'Matches in den letzten 365 Tagen (Minimum beider)': ('matches_365', [0, 10, 20, 40, 60, INF]),
    'Karriere-Matches (Minimum beider)': ('career', [0, 20, 50, 100, 250, INF]),
    'Runde': ('round', None),
    'Turnierstufe': ('tourney_level', None),
    'Untergrund': ('surface', None),
    'Favoriten-Band (p des Markt-Favoriten)': ('favorite_p', [0.5, 0.6, 0.7, 0.8, 0.9, 1.0001]),
    'Jahr': ('year', None),
    'Marktquelle': ('market_source', None),
}
# Flags für die Liste der größten Verluste
FEW_CAREER = 10
LONG_BREAK = 180


# ------------------------------------------------------------------ Historie je Spieler

def player_history(matches):
    """
    Rohdaten (Schema data/matches.csv) -> lange Tabelle (tour, player, date) mit einem Eintrag je Spieler und Match,
    sortiert. Datum wie im Backtest (echtes Matchdatum, sonst Turnierstart).
    """
    from ..chronology import match_dates

    df = matches.dropna(subset=['winner_name', 'loser_name', 'tourney_date']).copy()
    df['date'] = match_dates(df)
    df = df[df['date'].notna()]
    tour = df['tour'].fillna('atp') if 'tour' in df else pd.Series('atp', index=df.index)
    long = pd.concat([pd.DataFrame({'tour': tour, 'player': df[c], 'date': df['date']})
                      for c in ('winner_name', 'loser_name')], ignore_index=True)
    return long.sort_values(['tour', 'player', 'date'], kind='mergesort').reset_index(drop=True)


def activity(predictions, history):
    """
    Je Match und Spieler aus der Historie (nur Tage vor dem Match): Tage seit dem letzten Match, Matches in den letzten
    365 Tagen, Karriere-Matches. -> DataFrame mit rest_days (Maximum beider, NaN ohne Vormatch), matches_365 und
    career (Minimum beider), Index wie predictions.
    """
    dates = {k: g['date'].to_numpy('datetime64[ns]') for k, g in history.groupby(['tour', 'player'], sort=False)}
    empty = np.array([], dtype='datetime64[ns]')
    when = pd.to_datetime(predictions['date']).to_numpy('datetime64[ns]')
    year = np.timedelta64(365, 'D')
    per_side = {}
    for side in ('a', 'b'):
        rest, recent, career = (np.full(len(predictions), np.nan) for _ in range(3))
        keys = zip(predictions['tour'].fillna('atp'), predictions[f'player_{side}'])
        for i, (key, t) in enumerate(zip(keys, when)):
            d = dates.get(key, empty)
            n = np.searchsorted(d, t, side='left')  # nur Tage vor dem Match
            career[i] = n
            recent[i] = n - np.searchsorted(d, t - year, side='left')
            if n:
                rest[i] = (t - d[n - 1]) / np.timedelta64(1, 'D')
        per_side[side] = (rest, recent, career)
    (ra, qa, ca), (rb, qb, cb) = per_side['a'], per_side['b']
    return pd.DataFrame({'rest_days': np.fmax(ra, rb),
                         'rest_days_known': ~(np.isnan(ra) | np.isnan(rb)),
                         'matches_365': np.minimum(qa, qb), 'career': np.minimum(ca, cb)},
                        index=predictions.index)


# ------------------------------------------------------------------ Tabellen

def sample(predictions, model):
    """Stichprobe des Markt-Vergleichs mit Gap je Match und den Spalten für die Schnitte."""
    s = metrics.common_sample(predictions, ['market', model])
    if 'level' in s:
        s = s[s['level'].fillna('main') == 'main']
    s = s.copy()
    s['loss_model'] = metrics.pointwise_log_loss(s['label'], s[f'p_{model}'])
    s['loss_market'] = metrics.pointwise_log_loss(s['label'], s['p_market'])
    s['gap'] = s['loss_model'] - s['loss_market']
    s['disagreement'] = (s[f'p_{model}'] - s['p_market']).abs()
    s['favorite_p'] = np.maximum(s['p_market'], 1 - s['p_market'])
    if 'year' not in s:
        s['year'] = pd.to_datetime(s['date']).dt.year
    return s


def _labels(col, edges):
    def fmt(v):
        if v == INF:
            return '∞'
        return f"{v:g}" if v != 1.0001 else '1'
    return [f"{fmt(lo)}–{fmt(hi)}" for lo, hi in zip(edges[:-1], edges[1:])]


def groups(s, col, edges):
    """Gruppenschlüssel je Match: Band nach edges (links geschlossen) oder die Kategorie; fehlend = 'unbekannt'."""
    if col not in s:
        return None
    if edges is None:
        return s[col].astype(object).where(s[col].notna(), 'unbekannt').astype(str)
    band = pd.cut(s[col], edges, right=False, labels=_labels(col, edges))
    return band.astype(object).where(band.notna(), 'unbekannt')


def cut_table(s, col, edges, total_gap=None):
    """Je Gruppe: n, Anteil der Matches, Gap (Mittel), Standardfehler, Anteil am gesamten Gap, Log Loss beider."""
    g = groups(s, col, edges)
    if g is None:
        return None
    total = s['gap'].sum() if total_gap is None else total_gap
    order = list(_labels(col, edges)) + ['unbekannt'] if edges is not None else None
    rows = []
    for key, part in s.groupby(g, sort=edges is None, observed=True):
        n = len(part)
        rows.append({'Gruppe': key, 'n': n, 'Anteil Matches': n / len(s), 'Gap': part['gap'].mean(),
                     'SE': part['gap'].std(ddof=1) / np.sqrt(n) if n > 1 else np.nan,
                     'Anteil am Gap': part['gap'].sum() / total if total else np.nan,
                     'LL Modell': part['loss_model'].mean(), 'LL Markt': part['loss_market'].mean()})
    out = pd.DataFrame(rows)
    if order is not None and len(out):
        out['_o'] = out['Gruppe'].map({k: i for i, k in enumerate(order)})
        out = out.sort_values('_o').drop(columns='_o')
    return out.reset_index(drop=True)


def platt_slopes(predictions, model):
    """Platt-Steigung (logistische Regression label ~ a * logit(p) + b) je Tour und Level, alle gespielten Matches."""
    df = predictions[(predictions['status'] != 'W/O') & predictions[f'p_{model}'].notna()]
    level = df['level'].fillna('main') if 'level' in df else pd.Series('main', index=df.index)
    rows = []
    for (tour, lv), part in df.groupby([df['tour'].fillna('atp'), level]):
        if len(part) < 100:
            continue
        x = logit(part[f'p_{model}'].to_numpy(float))
        a, b = fit_logistic(np.column_stack([x, np.ones_like(x)]), part['label'].to_numpy(float), l2=1e-6)
        rows.append({'Tour': tour.upper(), 'Level': lv, 'n': len(part), 'Steigung': a, 'Achsenabschnitt': b})
    return pd.DataFrame(rows)


def top_losses(s, model, n=TOP_N):
    """Die n Matches mit dem größten Gap, mit Daten-Flags."""
    top = s.sort_values('gap', ascending=False).head(n).copy()
    flags = []
    for r in top.to_dict('records'):
        f = []
        if r.get('rank_a', 0) >= MISSING_RANK or r.get('rank_b', 0) >= MISSING_RANK:
            f.append('Rang fehlt')
        if pd.notna(r.get('career')) and r['career'] < FEW_CAREER:
            f.append(f"Karriere < {FEW_CAREER}")
        if not r.get('rest_days_known', True):
            f.append('kein Vormatch')
        elif pd.notna(r.get('rest_days')) and r['rest_days'] > LONG_BREAK:
            f.append(f"Pause > {LONG_BREAK} Tage")
        flags.append(', '.join(f))
    top['Flags'] = flags
    cols = {'date': 'Datum', 'tourney_name': 'Turnier', 'round': 'Runde', 'player_a': 'Spieler A',
            'player_b': 'Spieler B', 'label': 'A gewinnt', f'p_{model}': 'p Modell', 'p_market': 'p Markt',
            'gap': 'Gap', 'career': 'Karriere (min)', 'rest_days': 'Pause (max)', 'Flags': 'Flags'}
    top['date'] = pd.to_datetime(top['date']).dt.strftime('%Y-%m-%d')
    for c in ('career', 'rest_days', 'label'):
        if c in top:
            top[c] = top[c].round().astype('Int64')
    return top[[c for c in cols if c in top]].rename(columns=cols).reset_index(drop=True)


def compare_cuts(s, other, col, edges):
    """Gap dieser Stichprobe minus Gap der anderen je Gruppe, auf den gemeinsamen Matches (Gruppen von dieser)."""
    common = s.join(other[['match_id', 'gap']].set_index('match_id').rename(columns={'gap': 'gap_other'}),
                    on='match_id', how='inner')
    g = groups(common, col, edges)
    if g is None or common.empty:
        return None
    rows = []
    for key, part in common.groupby(g, sort=edges is None, observed=True):
        d = part['gap'] - part['gap_other']
        rows.append({'Gruppe': key, 'n': len(part), 'Gap': part['gap'].mean(), 'Gap andere': part['gap_other'].mean(),
                     'Differenz': d.mean(), 'SE': d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else np.nan})
    out = pd.DataFrame(rows)
    if edges is not None and len(out):
        order = {k: i for i, k in enumerate(list(_labels(col, edges)) + ['unbekannt'])}
        out = out.sort_values('Gruppe', key=lambda x: x.map(order))
    return out.reset_index(drop=True)


# ------------------------------------------------------------------ Bericht

def _md(df, pct=('Anteil Matches', 'Anteil am Gap'), digits=4):
    if df is None or df.empty:
        return '_keine Daten_\n'
    df = df.copy()
    for c in df.columns:
        if c in pct:
            df[c] = df[c].map(lambda v: '' if pd.isna(v) else f"{v:.0%}")
        elif df[c].dtype.kind == 'f':
            df[c] = df[c].map(lambda v: '' if pd.isna(v) else f"{v:+.{digits}f}" if c in (
                'Gap', 'Gap andere', 'Differenz') else f"{v:.{digits}f}")
    head = '| ' + ' | '.join(map(str, df.columns)) + ' |'
    sep = '|' + '|'.join('---' for _ in df.columns) + '|'
    body = ['| ' + ' | '.join(str(v).replace('|', '/') for v in r) + ' |' for r in df.itertuples(index=False)]
    return '\n'.join([head, sep] + body) + '\n'


def enrich(predictions, history):
    if history is None:
        return predictions
    act = activity(predictions, history)
    return predictions.join(act)


def report(predictions, model='gbdt', history=None, other=None, source='', other_source='', top_n=TOP_N):
    """Markdown-Bericht (siehe Modul-Docstring). other: zweite Vorhersage-Datei für --compare."""
    preds = enrich(predictions, history)
    lines = [f"# Diagnose: {model} gegen den Markt", '',
             f"Quelle: `{source}`" + (f", verglichen mit `{other_source}`" if other is not None else ''),
             'Stichprobe: Haupttour, scharfer Preis, ohne W/O. Gap = Log Loss Modell − Log Loss Markt, positiv = '
             'Modell schlechter. SE = Standardfehler des Mittels.', '']
    for tour in sorted(preds['tour'].fillna('atp').unique()):
        s = sample(preds[preds['tour'].fillna('atp') == tour], model)
        if s.empty:
            continue
        lo, hi = pd.to_datetime(s['date']).min(), pd.to_datetime(s['date']).max()
        lines += [f"## {tour.upper()}", '',
                  f"{len(s)} Matches ({lo:%d.%m.%Y} bis {hi:%d.%m.%Y}), Log Loss Modell {s['loss_model'].mean():.4f}, "
                  f"Markt {s['loss_market'].mean():.4f}, Gap {s['gap'].mean():+.4f}.", '']
        o = None
        if other is not None:
            op = other[other['tour'].fillna('atp') == tour]
            o = sample(op, model) if len(op) else None
        for title, (col, edges) in CUTS.items():
            t = cut_table(s, col, edges)
            if t is None:
                continue
            lines += [f"### {title}", '', _md(t)]
            if o is not None and not o.empty:
                c = compare_cuts(s, o, col, edges)
                lines += ['Differenz zur Vergleichsdatei (gemeinsame Matches):', '', _md(c)]
        lines += [f"### Die {top_n} größten Verluste gegen den Markt", '', _md(top_losses(s, model, top_n), digits=3)]
    lines += ['## Platt-Steigung je Tour und Level', '',
              'Alle gespielten Matches mit Vorhersage. 1 = gut kalibriert, < 1 zu sicher, > 1 zu vorsichtig.', '',
              _md(platt_slopes(preds, model), digits=3)]
    return '\n'.join(lines)


def load_history(path, tours):
    cols = ['tour', 'tourney_id', 'tourney_date', 'match_date', 'match_num', 'round', 'winner_name', 'loser_name']
    df = pd.read_csv(path, usecols=lambda c: c in cols, dtype={'tourney_date': str, 'match_date': str},
                     low_memory=False)
    if tours is not None:
        df = df[df['tour'].isin(tours)]
    return player_history(df)


def main(argv=None):
    from ..sources.common import MATCHES_PATH

    ap = argparse.ArgumentParser(description="Wo verliert das Modell gegen den Markt? (#39)")
    ap.add_argument('--predictions', default=os.path.join(REPO_ROOT, 'data', 'eval', 'predictions.parquet'))
    ap.add_argument('--model', default='gbdt')
    ap.add_argument('--compare', default=None, help="Zweite Vorhersage-Datei, Tabellen als Differenz")
    ap.add_argument('--matches', default=MATCHES_PATH, help="Historie für Aktivität und Karriere-Matches")
    ap.add_argument('--no-history', action='store_true', help="Ohne Aktivität und Karriere-Matches")
    ap.add_argument('--tour', default='all', help="atp | wta | all")
    ap.add_argument('--top', type=int, default=TOP_N)
    ap.add_argument('--out', default=OUT_PATH)
    args = ap.parse_args(argv)

    preds = pd.read_parquet(args.predictions)
    other = pd.read_parquet(args.compare) if args.compare else None
    if args.tour != 'all':
        preds = preds[preds['tour'] == args.tour]
        other = other[other['tour'] == args.tour] if other is not None else None
    if f'p_{args.model}' not in preds:
        ap.error(f"{args.predictions} hat keine Spalte p_{args.model}")
    history = None if args.no_history else load_history(args.matches, preds['tour'].unique())
    if other is not None and history is not None:
        other = enrich(other, history)
    text = report(preds, args.model, history, other, args.predictions, args.compare or '', args.top)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, 'w', encoding='utf-8') as f:
        f.write(text)
    print(f"Geschrieben: {args.out}")


if __name__ == "__main__":
    main()
