"""
Experiment-Runner nach docs/EXPERIMENTS.md (#37): gbdt-Varianten gegen das Standardmodell auf dem Dev-Fenster,
Annahmeregel, Eintrag ins Log.

    python -m src.evaluation.experiment --tour atp --variants gbdt.form,gbdt.plain --issue 47
    python -m src.evaluation.experiment --variants gbdt:seed=1 --issue 37 --gbdt-refit year    # Vorlauf
    python -m src.evaluation.experiment --variants gbdt:num_leaves=31 --params max_bin=63 --issue 52
    python -m src.evaluation.experiment --variants gbdt.form --mask-scores itf,challenger=0.35 --issue 42
    python -m src.evaluation.experiment --tour wta --variants gbdt:gaps=typical --mask-scores itf,challenger=quali,main=quali --issue 42

Ablauf je Tour: Walk-forward über das Fenster (Standard DEV) mit 'market', 'gbdt' und den Varianten, Tabelle von
metrics.compare_to_base (gepaarter Block-Bootstrap über Turnier × Woche auf derselben Stichprobe, #85; --cluster none
für den naiven), Entscheidung nach decide(), je Variante eine Zeile in docs/experiments/log.csv. Die Tabelle in docs/EXPERIMENTS.md zwischen den LOG_MARKERS wird aus der CSV neu
erzeugt.

- Varianten heißen 'gbdt.<gruppe>.<gruppe>:<key>=<wert>' (siehe models/gbdt.py). --params key=value gilt für alle
  Varianten (unbekannte Schlüssel gehen über GBDTParams.extra an LightGBM), nie für die Basis.
- Basis 'gbdt' ist das Standardmodell der Tour mit den Gruppen aus feature_groups.DEFAULT_GROUPS (seit #47: WTA
  serve + elox + activity, ATP activity + context + speed, seit #68). Basis und Varianten nutzen die Vorgeschichte
  der Tour (DEFAULT_HISTORY, #123), außer bei explizitem history=. Gruppen im Variantennamen kommen dazu
  ('gbdt.form' = Standard + form), 'gbdt.plain:history=2015' entspricht dem Modell vor #47. Frühere Log-Zeilen messen
  gegen das Modell ohne Gruppen.
- --gbdt-refit year ist ein Vorlauf: Die Entscheidung steht dann als 'Vorlauf: ...' im Log und zählt nicht.
- --window holdout nur mit --confirm, mit Warnung und Vermerk im Log (Holdout nur zur Abnahme eines Milestones).
- --mask-scores <level>[=<anteil>|=quali]: Ab Fensterbeginn fehlen die Scores dieser Level (wie live seit 06/2026,
  #42), ganz, zu einem Anteil oder in der Qualifikation. --mask-from <jahr> legt die Lücke früher, dann sieht auch das
  Training sie.
- --mask-stats <level>[=<anteil>]: dasselbe für die Aufschlag-Stats (w_/l_-Spalten), für Punkt 5 der Annahmeregel bei
  Gruppen, die Stats lesen (serve). Getroffen werden bei gleichem Anteil dieselben Matches wie bei --mask-scores.
- Jede Log-Zeile trägt in 'basis' die Gruppen der Basis 'gbdt' (seit #47 nicht mehr leer, basis_label).
  Die Maske gilt für Basis und Varianten.
- 'gbdt:history=<jahr>' und 'gbdt:elo2=<satz>' (#53, src/history.py) ändern den Datenstand der Variante: Die Rohdaten
  werden dann einmal ab dem frühesten Jahr geladen und je Datenstand vorbereitet (history.load_recipes).
  'gbdt:gaps=<art>' (#42) ändert, was ein Match ohne Spielstand in Form und Müdigkeit einträgt.
- --save <ordner> schreibt die Vorhersagen je Tour als Parquet. Läufe mit verschiedenen Masken vergleicht
  src.evaluation.compare_runs.
- Die Feature-Tabelle liegt im Cache (src/cache.py): Ein zweites Experiment auf denselben Daten und demselben Code
  baut sie nicht neu.

Die Daten werden standardmäßig nicht aktualisiert (--refresh), damit Läufe auf demselben Stand vergleichbar bleiben.
"""
import argparse
import csv
import os
import subprocess
import time
from datetime import date

import numpy as np
import pandas as pd

from .. import cache
from . import metrics
from .backtest import TOURS, _fmt, load_prepared, save, walk_forward
from .memprofile import peak_text
from .predictors import MODEL_COLUMNS, make_predictors, prepare_matches, tour_of

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LOG_PATH = os.path.join(REPO_ROOT, 'docs', 'experiments', 'log.csv')
DOC_PATH = os.path.join(REPO_ROOT, 'docs', 'EXPERIMENTS.md')
LOG_MARKERS = ('<!-- experiment-log:start -->', '<!-- experiment-log:end -->')

# Fenster aus docs/EXPERIMENTS.md, nur hier festgelegt
DEV = (2021, 2024)
# Seit #86 ab 01.01.2027 (2025–2026 ist verbraucht). Das Ende legt docs/ROADMAP.md vor dem ersten Blick fest
HOLDOUT = (2027, 2027)
WINDOWS = {'dev': DEV, 'holdout': HOLDOUT}
# Punkt 4 der Annahmeregel: Rauschgrenze (Streuung über zehn Seeds, #84, docs/BASELINE.md; bis 24.12.2026 0,0005). Eine
# Verbesserung der Haupttour um weniger als diesen Betrag ist vom Seed nicht zu unterscheiden.
NOISE_LL = 0.0007
# Level, die nach Punkt 3 nicht signifikant schlechter werden dürfen
GUARD_LEVELS = ('challenger', 'itf')
DECISION_REFIT = 'quarter'

LOG_COLUMNS = ['datum', 'commit', 'issue', 'tour', 'variante', 'fenster', 'refit', 'n', 'n_main', 'n_scharf',
               'dll_alle', 'dll_main', 'dll_main_scharf', 'ki_low', 'ki_high', 'quartale', 'entscheidung', 'gruende',
               'cpu_s', 'uhr_s', 'notiz', 'daten', 'basis']
# Basis der Log-Zeilen vor #47 (bis zur Übernahme der Standardgruppen am 18.12.2026): gbdt ohne Feature-Gruppen
BASIS_PLAIN = 'gbdt ohne Gruppen'

# Quelldateien, aus denen die Feature-Tabelle entsteht (Teil des Cache-Schlüssels)
TABLE_CODE = ['features.py', 'feature_groups.py', 'activity.py', 'context.py', 'matchup.py',
              'player_style.py', 'recovery.py', 'elo.py', 'score.py', 'chronology.py',
              'data_loader.py', os.path.join('evaluation', 'predictors.py'), os.path.join('models', 'gbdt.py')]


# ------------------------------------------------------------------ Annahmeregel

def _quarters(text):
    """'11/16' -> (11, 16)."""
    k, _, n = str(text).partition('/')
    return int(k), int(n)


def decide(table, model, refit=DECISION_REFIT, noise=NOISE_LL):
    """
    Annahmeregel aus docs/EXPERIMENTS.md auf die Tabelle von metrics.compare_to_base (eine Tour, eine Variante):
      1. Haupttour besser, 95-%-KI der Differenz ohne 0,
      2. in mindestens zwei Dritteln der Quartale besser (Quartale der Haupttour),
      3. kein Level aus GUARD_LEVELS signifikant schlechter (KI ganz über 0),
      4. Verbesserung der Haupttour mindestens die Rauschgrenze,
      5. live verfügbar: prüft niemand automatisch, steht deshalb im Ergebnis.
    -> (Entscheidung, Liste der verletzten Punkte). Ohne quartalsweisen Refit ist es ein Vorlauf.
    """
    rows = table[table['model'] == model].set_index('scope')
    failed = []
    if 'main' not in rows.index:
        failed.append("keine Matches der Haupttour")
    else:
        main = rows.loc['main']
        if not (main['mean_diff'] < 0 and main['ci_high'] < 0):
            failed.append(f"1: Haupttour {main['mean_diff']:+.4f}, KI [{main['ci_low']:+.4f}, {main['ci_high']:+.4f}]")
        k, n = _quarters(main['quarters_better'])
        if not n or 3 * k < 2 * n:
            failed.append(f"2: Quartale besser {k}/{n}")
        if not main['mean_diff'] <= -noise:
            failed.append(f"4: {main['mean_diff']:+.4f} liegt nicht über der Rauschgrenze {noise:.4f}")
    for level in GUARD_LEVELS:
        if level in rows.index and rows.loc[level, 'ci_low'] > 0:
            failed.append(f"3: {level} signifikant schlechter ({rows.loc[level, 'mean_diff']:+.4f})")
    failed.sort(key=lambda r: r[0])
    decision = 'verworfen' if failed else 'angenommen, wenn live verfügbar (Punkt 5)'
    if refit != DECISION_REFIT:
        decision = f"Vorlauf: {decision}"
    return decision, failed


# ------------------------------------------------------------------ Score-Maske (#42)

# Statt eines Anteils: genau die Qualifikation (Runden Q1 bis Q4). Seit 06/2026 fehlen die Scores bei Challengern und
# WTA dort, im Hauptfeld kaum
QUALI = 'quali'


def parse_mask(spec, option='--mask-scores'):
    """'itf,challenger=0.35,main=quali' -> {'itf': 1.0, 'challenger': 0.35, 'main': 'quali'}; leer -> {}."""
    out = {}
    for item in (spec or '').split(','):
        if not item.strip():
            continue
        level, _, share = item.partition('=')
        if share.strip() == QUALI:
            out[level.strip()] = QUALI
            continue
        share = float(share) if share.strip() else 1.0
        if not 0 < share <= 1:
            raise ValueError(f"{option}: Anteil {share} für {level} muss in (0, 1] liegen")
        out[level.strip()] = share
    return out


def _mask_hits(df, mask, start_year):
    """
    Zeilen, die eine Maske ab start_year trifft: je Level der Anteil, gewählt nur nach Turnier, Spielern und Datum, oder
    die Qualifikation (QUALI).
    """
    year = pd.to_numeric(df['tourney_date'].astype(str).str[:4], errors='coerce')
    key = df[['tourney_id', 'tourney_date', 'winner_name', 'loser_name']].astype(str)
    u = pd.util.hash_pandas_object(key, index=False).to_numpy() % 1_000_000 / 1_000_000
    level = df['level'].fillna('main').replace('', 'main') if 'level' in df else pd.Series('main', index=df.index)
    hit = u < level.map({k: v for k, v in mask.items() if v != QUALI}).fillna(0).to_numpy(float)
    quali = [k for k, v in mask.items() if v == QUALI]
    if quali:
        hit |= (level.isin(quali) & df['round'].astype(str).str.fullmatch(r'Q\d')).to_numpy(bool)
    return (year >= start_year).to_numpy() & hit & (df['score'].astype(str) != 'W/O').to_numpy()


def mask_scores(df, mask, start_year):
    """
    Scores und Spieldauer der Level in mask ab start_year entfernen, je Level den angegebenen Anteil. Welche Matches
    es trifft, hängt nur von Turnier, Spielern und Datum ab (gleich in jedem Lauf). W/O bleibt erkennbar.
    """
    if not mask:
        return df
    df = df.copy()
    hit = _mask_hits(df, mask, start_year)
    df.loc[hit, 'score'] = np.nan
    if 'minutes' in df:
        df.loc[hit, 'minutes'] = np.nan
    return df


def mask_stats(df, mask, start_year):
    """
    Aufschlag-Stats (feature_groups.STAT_COLUMNS) der Level in mask ab start_year entfernen, wie live seit dem
    Sackmann-Ende (DETAILS.md, Datenquellen: ITF ohne Stats, Challenger und WTA-Haupttour nur zum Teil). Auswahl wie
    mask_scores: bei gleichem Anteil trifft es dieselben Matches.
    """
    if not mask:
        return df
    from ..feature_groups import STAT_COLUMNS
    df = df.copy()
    hit = _mask_hits(df, mask, start_year)
    cols = [c for c in STAT_COLUMNS if c in df]
    df[cols] = df[cols].apply(pd.to_numeric, errors='coerce')
    df.loc[hit, cols] = np.nan
    return df


def mask_text(mask):
    return ','.join(f"{k}={v}" if v == QUALI else f"{k}={v:g}" for k, v in mask.items())


def apply_masks(df, score_mask, stat_mask, start_year):
    return mask_stats(mask_scores(df, score_mask or {}, start_year), stat_mask or {}, start_year)


def basis_label(tour, base='gbdt', data_start=None):
    """
    Was die Basis in einem Lauf auf der Tour ist, für die Spalte 'basis' im Log: 'gbdt + serve + elox' oder BASIS_PLAIN,
    bei einer Basis mit Einstellungen (--base gbdt:num_leaves=31) mit diesen dahinter.
    """
    from ..feature_groups import default_gaps
    from ..history import recipe_of
    from ..models.gbdt import variant_groups
    groups = variant_groups(base, tour)
    label = 'gbdt + ' + ' + '.join(groups) if groups else BASIS_PLAIN
    recipe = recipe_of(base, tour=tour, data_start=data_start)
    if recipe.history is not None:
        label += f', Historie ab {recipe.history}'
    if tour is not None and recipe.gaps is None and default_gaps(tour) != 'half':  # 'half' galt bis #42
        label += f', gaps={default_gaps(tour)}'
    settings = ':'.join(s for s in base.split(':')[1:] if not s.startswith('history='))
    return f"{label} ({settings})" if settings else label


# ------------------------------------------------------------------ Lauf

def table_cache_key(tour, first_year, last_year, mask, matches_path=None, stat_mask=None, data_stamp=None,
                    mask_from=None):
    from ..data_loader import MATCHES_PATH
    key = {'matches': cache.file_stamp(matches_path or MATCHES_PATH), 'code': cache.code_hash(TABLE_CODE),
           'tour': tour, 'years': (first_year, last_year), 'mask': sorted(mask.items())}
    if mask_from:
        key['mask_from'] = mask_from
    if stat_mask:  # nur mit Maske im Schlüssel, damit Tabellen ohne Stat-Maske im Cache gültig bleiben
        key['stat_mask'] = sorted(stat_mask.items())
    if data_stamp:
        key['daten'] = data_stamp
    return key


def run_tour(df, variants, window, refit='quarter', overrides=None, mask=None, cache_key=None, n_boot=2000, seed=0,
             log=print, cluster=metrics.DEFAULT_CLUSTER, data_start=None, stat_mask=None, base='gbdt'):
    """
    Walk-forward einer Tour mit market, gbdt und den Varianten. df: Rohdaten (Schema data/matches.csv) einer Tour.
    -> (Vorhersagen, Tabelle von compare_to_base, Predictor-Objekte).
    data_start: Beginn der Basis, wenn Varianten einen eigenen Datenstand haben (history=, elo2=, #53); df reicht dann
    bis zum frühesten Jahr der Varianten zurück.
    """
    from ..history import Recipe, prepare_recipes, recipe_of
    df = apply_masks(df, mask, stat_mask, window[0])
    recipes = list(dict.fromkeys(r for v in [base] + list(variants) if (r := recipe_of(v, overrides))))
    sources = None
    if recipes:
        if data_start is None:
            raise ValueError("Varianten mit history=/elo2= brauchen data_start (Beginn der Basis)")
        sources = prepare_recipes(df, recipes, data_start)
        matches = sources[Recipe()]
    else:
        matches = prepare_matches(df, columns=MODEL_COLUMNS)
    return run_tour_prepared(matches, variants, window, refit=refit, overrides=overrides, cache_key=cache_key,
                             n_boot=n_boot, seed=seed, log=log, cluster=cluster, sources=sources, base=base)


def run_tour_prepared(matches, variants, window, refit='quarter', overrides=None, cache_key=None, n_boot=2000, seed=0,
                      log=print, cluster=metrics.DEFAULT_CLUSTER, sources=None, base='gbdt', recipes=None):
    """
    Wie run_tour, aber auf vorbereiteten Matches (backtest.load_prepared, Maske schon angewandt). main nimmt diesen
    Weg, damit kein Rohframe neben dem Walk-forward liegen bleibt (#80). base: Modell, gegen das die Varianten
    gemessen werden (Standard 'gbdt', --base); 'gbdt' darf dann selbst eine Variante sein.
    sources: {history.Recipe: vorbereitete Matches} für Varianten mit eigenem Datenstand (history=, elo2=, #53).
    """
    variants = [v for v in variants if v != base]
    start, end = window
    predictors = make_predictors(['market', base] + list(variants), gbdt_refit=refit, gbdt_overrides=overrides,
                                 tour=tour_of(matches))
    gbdts = [p for p in predictors if hasattr(p, 'shared')]
    if cache_key is not None:
        shared = gbdts[0].shared
        shared.cache_key, shared.log = cache_key, log
    if recipes or any(getattr(p, 'recipe', None) for p in gbdts):
        from ..history import attach_sources
        attach_sources(gbdts, sources, cache_key=cache_key, log=log, recipes=recipes)
    predictions = walk_forward(matches, predictors, start, end, log=log, warmup=0)
    table = metrics.compare_to_base(predictions, [base] + list(variants), base=base, n_boot=n_boot, seed=seed,
                                    cluster=cluster)
    return predictions, table, predictors


def log_rows(table, variants, decisions, meta):
    """Je Variante eine Log-Zeile (Dict mit LOG_COLUMNS)."""
    rows = []
    for v in variants:
        t = table[table['model'] == v].set_index('scope')
        get = (lambda scope, col: t.loc[scope, col] if scope in t.index else np.nan)
        decision, failed = decisions[v]
        rows.append({**meta, 'variante': v, 'n': get('alle', 'n'), 'n_main': get('main', 'n'),
                     'n_scharf': get('main, scharfer Preis', 'n'), 'dll_alle': get('alle', 'mean_diff'),
                     'dll_main': get('main', 'mean_diff'), 'dll_main_scharf': get('main, scharfer Preis', 'mean_diff'),
                     'ki_low': get('main', 'ci_low'), 'ki_high': get('main', 'ci_high'),
                     'quartale': get('main', 'quarters_better'), 'entscheidung': decision,
                     'gruende': '; '.join(failed)})
    return rows


def append_log(rows, path=LOG_PATH):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    new = not os.path.exists(path) or os.path.getsize(path) == 0
    if not new:
        with open(path, encoding='utf-8') as f:
            header = f.readline().strip().split(',')
        if header != LOG_COLUMNS:  # ältere Kopfzeile (z.B. vor 'basis'): einmal auf LOG_COLUMNS umschreiben
            old = pd.read_csv(path, dtype=str, keep_default_na=False)
            for c in LOG_COLUMNS:
                if c not in old:
                    old[c] = BASIS_PLAIN if c == 'basis' else ''
            old[LOG_COLUMNS].to_csv(path, index=False, encoding='utf-8', lineterminator='\n')
    with open(path, 'a', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=LOG_COLUMNS, extrasaction='ignore')
        if new:
            w.writeheader()
        for r in rows:
            w.writerow({k: _csv_value(r.get(k)) for k in LOG_COLUMNS})


def _csv_value(v):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return ''
    if isinstance(v, (float, np.floating)):
        return f"{v:.6f}"
    return v


def _de(v, digits=4, sign=True):
    """0.00031 -> '+0,0003', -0.0012 -> '−0,0012', leer -> ''."""
    if v == '' or v is None or pd.isna(v):
        return ''
    text = f"{float(v):+.{digits}f}" if sign else f"{float(v):.{digits}f}"
    return text.replace('-', '−').replace('.', ',')


def _int_de(v):
    return '' if v == '' or pd.isna(v) else f"{int(float(v)):,}".replace(',', '.')


def log_table(path=LOG_PATH):
    """Markdown-Tabelle aus der Log-CSV."""
    head = ("| Datum | Issue | Commit | Tour | Variante | Fenster, Refit | n (Haupttour) | alle Level | Haupttour "
            "| Haupttour scharf | 95-%-KI Haupttour | Quartale | Entscheidung | CPU |\n"
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    if not os.path.exists(path):
        return head
    log = pd.read_csv(path, dtype=str, keep_default_na=False)
    lines = [head]
    for r in log.to_dict('records'):
        when = pd.Timestamp(r['datum']).strftime('%d.%m.%Y') if r['datum'] else ''
        ci = f"[{_de(r['ki_low'])}, {_de(r['ki_high'])}]" if r['ki_low'] else ''
        decision = r['entscheidung'] + (f" ({r['gruende']})" if r['gruende'] else '')
        window = r['fenster'] + (f", {r['refit']}" if r['refit'] else '') + (f", {r['notiz']}" if r['notiz'] else '')
        window += f", Basis {r['basis']}" if r.get('basis') else ''
        cpu = f"{float(r['cpu_s']) / 60:.0f} min" if r['cpu_s'] else ''
        lines.append(f"| {when} | #{r['issue']} | {r['commit']} | {r['tour'].upper()} | `{r['variante']}` | {window} "
                     f"| {_int_de(r['n_main'])} | {_de(r['dll_alle'])} | {_de(r['dll_main'])} "
                     f"| {_de(r['dll_main_scharf'])} | {ci} | {r['quartale']} | {decision} | {cpu} |")
    return '\n'.join(lines)


def update_doc(log_path=LOG_PATH, doc_path=DOC_PATH):
    """Ersetzt in docs/EXPERIMENTS.md den Teil zwischen den LOG_MARKERS durch die Tabelle aus der CSV."""
    with open(doc_path, encoding='utf-8') as f:
        text = f.read()
    start, end = LOG_MARKERS
    if start not in text or end not in text:
        raise ValueError(f"{doc_path}: Markierungen {start} und {end} fehlen")
    before, rest = text.split(start, 1)
    _, after = rest.split(end, 1)
    with open(doc_path, 'w', encoding='utf-8', newline='\n') as f:
        f.write(f"{before}{start}\n{log_table(log_path)}\n{end}{after}")


def git_commit():
    """Kurzer Hash von HEAD, '+' bei ungesicherten Änderungen im Code."""
    try:
        head = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], cwd=REPO_ROOT, capture_output=True, text=True,
                              check=True).stdout.strip()
        dirty = subprocess.run(['git', 'status', '--porcelain', '--', 'src'], cwd=REPO_ROOT, capture_output=True,
                               text=True).stdout.strip()
        return head + ('+' if dirty else '')
    except (OSError, subprocess.CalledProcessError):
        return ''


def require_confirm(ap, args):
    """Für Auswertungen mit --end: Abbruch, wenn das Fenster in den Holdout reicht und --confirm fehlt (#86)."""
    if args.end >= HOLDOUT[0] and not args.confirm:
        ap.error(f"--end {args.end} reicht in den Holdout (ab 01.01.{HOLDOUT[0]}): nur mit --confirm, zur Abnahme eines "
                 "Milestones (docs/EXPERIMENTS.md)")


def parse_args(argv=None):
    from ..config import default_config

    ap = argparse.ArgumentParser(description="gbdt-Varianten nach docs/EXPERIMENTS.md messen und ins Log eintragen")
    ap.add_argument('--variants', required=True,
                    help="Kommagetrennt, z.B. gbdt.serve,gbdt.serve.form oder gbdt:seed=1 (siehe models/gbdt.py)")
    ap.add_argument('--base', default='gbdt',
                    help="Basis, gegen die gemessen wird (Standard gbdt = Standardmodell der Tour), z.B. gbdt.plain; "
                         "dann darf gbdt unter --variants stehen")
    ap.add_argument('--issue', required=True, type=int, help="Issue, zu dem das Experiment gehört")
    ap.add_argument('--tour', default='all', help="atp | wta | all (jede Tour getrennt, eine Entscheidung je Tour)")
    ap.add_argument('--window', default='dev', choices=sorted(WINDOWS),
                    help=f"dev = {DEV[0]}–{DEV[1]} (Standard), holdout = ab {HOLDOUT[0]} (nur mit --confirm)")
    ap.add_argument('--confirm', action='store_true', help="Holdout wirklich auswerten (Abnahme eines Milestones)")
    ap.add_argument('--gbdt-refit', default='quarter', help="quarter (Entscheidung) | year (Vorlauf) | month")
    ap.add_argument('--params', nargs='*', default=[], metavar='KEY=VALUE',
                    help="Einstellungen für alle Varianten (GBDTParams-Felder, sonst GBDTParams.extra)")
    ap.add_argument('--mask-scores', default='', metavar='LEVEL[=ANTEIL|=quali],...',
                    help="Ab Fensterbeginn Scores dieser Level entfernen, z.B. itf, itf,challenger=0.35 oder "
                         "itf,challenger=quali (nur die Qualifikation, #42)")
    ap.add_argument('--mask-from', type=int, default=None, metavar='JAHR',
                    help="Masken schon ab diesem Turnierjahr statt ab Fensterbeginn, dann fehlen sie auch im Training")
    ap.add_argument('--mask-stats', default='', metavar='LEVEL[=ANTEIL|=quali],...',
                    help="Ab Fensterbeginn Aufschlag-Stats dieser Level entfernen, z.B. itf,challenger=0.37 (#47, Punkt 5)")
    ap.add_argument('--note', default='', help="Freitext für die Log-Zeile")
    ap.add_argument('--save', default=None, metavar='ORDNER',
                    help="Vorhersagen als <ordner>/<tour>.parquet speichern (für src.evaluation.compare_runs)")
    ap.add_argument('--data-start', type=int, default=default_config.data_years_start)
    ap.add_argument('--bootstrap', type=int, default=2000)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--cluster', default=metrics.DEFAULT_CLUSTER, choices=[*metrics.CLUSTERS, 'none'],
                    help="Cluster für die Bootstrap-KI (#85): tourney_week (Standard), player_week oder none (naiv, wie "
                         "vor #85). Abweichungen vom Standard stehen in der Notiz der Log-Zeile")
    ap.add_argument('--refresh', action='store_true', help="data/matches.csv vorher aktualisieren")
    ap.add_argument('--no-cache', action='store_true', help="Feature-Tabelle nicht aus dem Cache laden/speichern")
    ap.add_argument('--no-log', action='store_true', help="Nichts ins Log schreiben (Probelauf)")
    ap.add_argument('--log-path', default=LOG_PATH)
    ap.add_argument('--doc-path', default=DOC_PATH)
    args = ap.parse_args(argv)
    if args.window == 'holdout' and not args.confirm:
        ap.error("--window holdout nur zusammen mit --confirm: Der Holdout dient nur der Abnahme eines Milestones "
                 "(docs/EXPERIMENTS.md)")
    args.variant_list = [v.strip() for v in args.variants.split(',') if v.strip()]
    if not [v for v in args.variant_list if v != args.base]:
        ap.error(f"--variants braucht mindestens eine Variante neben der Basis {args.base}")
    if args.base != 'gbdt' and args.params:
        ap.error("--params gilt nur für Varianten; mit --base die Einstellungen in die Namen schreiben")
    from ..models.gbdt import parse_overrides, parse_variant
    try:
        args.overrides = parse_overrides(args.params)
        for v in args.variant_list + [args.base]:
            if parse_variant(v) is None:
                raise ValueError(f"{v} ist keine gbdt-Variante")
        args.mask = parse_mask(args.mask_scores)
        args.stat_mask = parse_mask(args.mask_stats, '--mask-stats')
        if args.mask_from and not (args.mask or args.stat_mask):
            raise ValueError("--mask-from braucht --mask-scores oder --mask-stats")
        if args.mask_from and args.mask_from > WINDOWS[args.window][0]:
            raise ValueError(f"--mask-from {args.mask_from} liegt nach dem Fensterbeginn {WINDOWS[args.window][0]}")
        from ..history import model_recipes
        tours = TOURS if args.tour == 'all' else [args.tour]
        args.recipes = {t: model_recipes([args.base] + args.variant_list, t, args.data_start, args.overrides)
                        for t in tours}
    except ValueError as e:
        ap.error(str(e))
    return args


def main(argv=None):
    args = parse_args(argv)
    window = WINDOWS[args.window]
    variants = [v for v in args.variant_list if v != args.base]
    notes = [args.note] if args.note else []
    if args.window == 'holdout':
        print("\n" + "!" * 78 + "\nHOLDOUT: Nur zur Abnahme eines Milestones. Nach diesem Lauf nichts mehr am Modell "
              "nachbessern.\n" + "!" * 78)
        notes.append('HOLDOUT')
    if args.mask:
        notes.append('Maske ' + mask_text(args.mask))
    if args.stat_mask:
        notes.append('Stat-Maske ' + mask_text(args.stat_mask))
    if args.mask_from:
        notes.append(f'Masken ab {args.mask_from}')
    if args.overrides:
        notes.append('--params ' + ' '.join(args.params))
    if args.cluster != metrics.DEFAULT_CLUSTER:
        notes.append(f"KI {'naiv' if args.cluster == 'none' else args.cluster}")
    if args.gbdt_refit != DECISION_REFIT:
        print(f"Refit {args.gbdt_refit}: Vorlauf, die Entscheidung fällt mit --gbdt-refit {DECISION_REFIT}.")

    # Je Tour laden, maskieren und vorbereiten; der Rohframe ist vor dem Walk-forward frei (#80)
    commit = git_commit()
    for i, (tour, recipes) in enumerate(args.recipes.items()):
        print(f"\n{'#' * 20} {tour.upper()} {window[0]}–{window[1]} {'#' * 20}")
        t0, c0 = time.time(), time.process_time()
        masks = lambda d: apply_masks(d, args.mask, args.stat_mask, args.mask_from or window[0])  # noqa: E731
        sources = None
        if recipes:  # Vorgeschichte je Tour einschließlich der Basis (#123)
            from ..history import Recipe, load_recipes
            sources = load_recipes(tour, recipes.values(), args.data_start, window[1], refresh=args.refresh and i == 0,
                                   transform=masks)
            matches = sources[Recipe()]
        else:
            matches = load_prepared(tour, args.data_start, window[1], refresh=args.refresh and i == 0,
                                    transform=masks)
        # Erst nach einem möglichen --refresh mit dem tatsächlich geladenen Datenstand bilden.
        stamp = matches.attrs['daten']
        key = None if args.no_cache else table_cache_key(tour, args.data_start, window[1], args.mask,
                                                         stat_mask=args.stat_mask, data_stamp=stamp,
                                                         mask_from=args.mask_from)
        predictions, table, _ = run_tour_prepared(matches, variants, window, refit=args.gbdt_refit, overrides=args.overrides,
                                        cache_key=key, n_boot=args.bootstrap, seed=args.seed,
                                        cluster=args.cluster, sources=sources, base=args.base, recipes=recipes)
        del matches, sources
        if args.save:
            print(f"Vorhersagen: {save(predictions, os.path.join(args.save, tour + '.parquet'))}")
        cpu, wall = time.process_time() - c0, time.time() - t0
        print(f"\n=== Varianten gegen {args.base} (negativ = besser als {args.base}) ===")
        print(_fmt(table))
        decisions = {v: decide(table, v, refit=args.gbdt_refit) for v in variants}
        for v, (decision, failed) in decisions.items():
            print(f"\n{v}: {decision}" + ''.join(f"\n  - {f}" for f in failed))
        print(f"\nLaufzeit {tour.upper()}: {cpu / 60:.1f} CPU-Minuten, {wall / 60:.1f} Minuten Uhrzeit{peak_text()}")
        if args.no_log:
            continue
        meta = {'datum': date.today().isoformat(), 'commit': commit, 'issue': args.issue, 'tour': tour, 'daten': stamp,
                'fenster': f"{args.window} {window[0]}–{window[1]}", 'refit': args.gbdt_refit,
                'cpu_s': round(cpu), 'uhr_s': round(wall), 'notiz': '; '.join(notes),
                'basis': basis_label(tour, args.base, args.data_start)}
        append_log(log_rows(table, variants, decisions, meta), args.log_path)
        update_doc(args.log_path, args.doc_path)
        print(f"Eingetragen: {args.log_path}, {args.doc_path}")


if __name__ == "__main__":
    main()
