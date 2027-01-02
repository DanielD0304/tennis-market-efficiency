"""
Auswertung des Marktfehlers auf Challenger und ITF (#195). Die Tabellen und das Modell stehen in market_error.py:

    python -m src.evaluation.market_error --setup unterbau --build live --tour atp    # ebenso wta
    python -m src.evaluation.market_error --setup unterbau --issue 195                # auswerten, Log und CSV

Zwei Tests (Challenger, ITF), je ein Modell über beide Touren, jeder gegen zwei Vergleiche: den Preis und den Preis nur mit
Schieflage-Korrektur. Erst der zweite zeigt, ob unser Wissen über Spieler etwas beiträgt. Regeln und Schwellen sind vorab
in #195 festgelegt. Ein geschlagener Schlusskurs ist noch kein Wettgewinn (#49, #64).
"""
import os
import time
from datetime import date

import pandas as pd

from . import metrics
from .backtest import TOURS
from .experiment import NOISE_LL, REPO_ROOT, append_log, update_doc
from .market_error import MASKS, MAX_JUMP, N_BOOT, SKEW, UNTERBAU, VARIANT, _spec, walk

TESTS = UNTERBAU.levels
DECISION, REPORT = (2023, 2024), (2025, 2026)  # 2025–2026 ist verbraucht (#86) und wird nur berichtet
MIN_MATCHES = 8000
MIN_QUARTERS = 6
TOO_GOOD = -0.010
RULED_OUT = -0.0015
BASES = {'market': 'Schlusskurs Valuebetennis, fair', SKEW: 'Schlusskurs mit Schieflage-Korrektur'}
CSV_PATH = os.path.join(REPO_ROOT, 'docs', 'experiments', 'market-error-195.csv')


def compare(predictions, level, base, model=VARIANT, **kwargs):
    """Eine Zeile aus metrics.compare_to_base: Modell gegen base auf einem Level."""
    table = metrics.compare_to_base(predictions, [model], base=base, levels=(level,), **{'n_boot': N_BOOT, **kwargs})
    return table[table['scope'].eq(level)].iloc[0]


def holm(p_values):
    """{Test: p} -> {Test: nach Holm korrigiertes p}."""
    out, worst = {}, 0.0
    for i, (key, p) in enumerate(sorted(p_values.items(), key=lambda kv: kv[1])):
        worst = max(worst, min(1.0, (len(p_values) - i) * p))
        out[key] = worst
    return out


def verdict(price, skew, p_holm):
    """Ergebnistabelle aus #195. price, skew: Zeilen von compare gegen beide Vergleiche. -> (Urteil, Gründe)."""
    if min(price['mean_diff'], skew['mean_diff']) < TOO_GOOD:
        return 'verdächtig', [f"besser als {TOO_GOOD}, erst Leck und Preise prüfen"]
    failed = []
    for name, row in (('Preis', price), ('Schieflage', skew)):
        if not row['mean_diff'] <= -NOISE_LL:
            failed.append(f"{name}: {row['mean_diff']:+.5f} erreicht -{NOISE_LL} nicht")
        if not row['ci_high'] < 0:
            failed.append(f"{name}: KI [{row['ci_low']:+.5f}, {row['ci_high']:+.5f}]")
        if int(row['quarters_better'].split('/')[0]) < MIN_QUARTERS:
            failed.append(f"{name}: Quartale besser {row['quarters_better']}")
    if not p_holm < 0.05:
        failed.append(f"p nach Holm {p_holm:.3f}")
    if not failed:
        return 'gut', []
    if price['ci_high'] < 0:
        return ('nur Schieflage' if not skew['ci_high'] < 0 else 'unklar'), failed
    if price['mean_diff'] >= 0 and price['ci_low'] > RULED_OUT:
        return 'schlecht', failed
    return 'unklar', failed


def without_best_weeks(predictions, base, k=5):
    """Ohne die k Turnierwochen mit dem größten Gewinn des Modells gegen base."""
    gain = pd.Series(metrics.pointwise_log_loss(predictions['label'], predictions[f'p_{VARIANT}'])
                     - metrics.pointwise_log_loss(predictions['label'], predictions[f'p_{base}']))
    week = pd.Series(metrics.cluster_keys(predictions))
    return predictions[~week.isin(gain.groupby(week).sum().nsmallest(k).index).to_numpy()]


def details(decided, later, level):
    """Pflichtprüfungen und Berichte aus #195, ohne Einfluss auf das Urteil. Je Schnitt gegen beide Vergleiche."""
    jump = (decided['p_market'] - decided['p_open']).abs().gt(MAX_JUMP)
    cuts = [('Gesamt', decided)] + [(str(y), g) for y, g in decided.groupby(decided['date'].dt.year)]
    cuts += [(t.upper(), g) for t, g in decided.groupby('tour')]
    cuts += [(f'ohne Preissprünge über {100 * MAX_JUMP:.0f} Punkte', decided[~jump]),
             ('nur beendete Matches', decided[decided['status'].eq('completed')])]
    cuts += [(f'{y} (Bericht)', g) for y, g in later.groupby(later['date'].dt.year)]
    rows = []
    for base in BASES:
        for label, part in cuts + [('ohne die fünf besten Turnierwochen', without_best_weeks(decided, base))]:
            rows.append({'test': level, 'vergleich': base, 'schnitt': label,
                         **compare(part, level, base).drop(['scope', 'model']).rename({f'll_{base}': 'll_base'}).to_dict()})
    rows.append({'test': level, 'vergleich': 'market', 'schnitt': 'nur Schieflage gegen Preis',
                 **compare(decided, level, 'market', SKEW).drop(['scope', 'model'])
                 .rename({'ll_market': 'll_base'}).to_dict()})
    return pd.DataFrame(rows)


def evaluate(frame):
    """-> {Level: (Zeilen je Vergleich, (Urteil, Gründe), p nach Holm)}, Einzelvergleiche."""
    clean = frame[~frame['suspicious']]
    counts = clean[clean['date'].dt.year.between(*DECISION)].groupby('level').size()
    short = {level: int(counts.get(level, 0)) for level in TESTS if counts.get(level, 0) < MIN_MATCHES}
    if short:
        raise SystemExit(f"Unter {MIN_MATCHES} Matches, nicht gemessen: {short}")
    rows, extras = {}, []
    for level in TESTS:
        part = clean[clean['level'].eq(level)]
        p = walk(part, DECISION[0], REPORT[1], UNTERBAU)
        decided = p[p['date'].dt.year.le(DECISION[1])].reset_index(drop=True)
        rows[level] = {base: compare(decided, level, base) for base in BASES}
        extras.append(details(decided, p[p['date'].dt.year.ge(REPORT[0])], level))
    p_holm = holm({level: max(r['p_boot'] for r in by_base.values()) for level, by_base in rows.items()})
    return {level: (r, verdict(r['market'], r[SKEW], p_holm[level]), p_holm[level]) for level, r in rows.items()}, \
        pd.concat(extras, ignore_index=True)


def log_entries(results, meta):
    """Vier Log-Zeilen: je Test und Vergleich eine. Die Haupttour-Spalten bleiben leer, das KI steht in der Notiz."""
    out = []
    for level, (rows, (decision, failed), p_holm) in results.items():
        for base, r in rows.items():
            out.append({**meta, 'variante': f'{VARIANT}.{level}', 'n': int(r['n']), 'dll_alle': r['mean_diff'],
                        'quartale': r['quarters_better'], 'basis': BASES[base], 'entscheidung': decision,
                        'gruende': '; '.join(failed),
                        'notiz': f"nur {level}, {int(r['n'])} Matches, 95-%-KI [{r['ci_low']:+.6f}, {r['ci_high']:+.6f}], "
                                 f"p nach Holm {p_holm:.4f}; {meta['notiz']}"})
    return out


def run(issue, commit):
    t0, c0 = time.time(), time.process_time()
    frames = {t: pd.read_parquet(UNTERBAU.table_path(t, 'live')) for t in TOURS}
    for tour, frame in frames.items():
        if frame.attrs['commit'] != commit or commit.endswith('+'):
            raise SystemExit(f"{tour}: Tabelle aus {frame.attrs['commit']}, Code ist {commit}. Erst committen und neu bauen.")
    results, extra = evaluate(pd.concat(frames.values(), ignore_index=True))
    for level, (_, (decision, failed), p) in results.items():
        print(f"\n=== {level}: {decision}, p nach Holm {p:.4f}" + ''.join(f"\n  - {f}" for f in failed))
        print(extra[extra['test'].eq(level)].to_string(index=False, float_format=lambda v: f"{v:+.5f}"))
    gaps = '; '.join(f"{t} Scores {_spec(MASKS[t][0])}, Stats {_spec(MASKS[t][1])}" for t in TOURS)
    attrs = [f.attrs for f in frames.values()]
    meta = {'datum': date.today().isoformat(), 'commit': commit, 'issue': issue, 'tour': '+'.join(TOURS),
            'fenster': f'dev {DECISION[0]}–{DECISION[1]}', 'refit': 'quarter',
            'notiz': f"Live-Lücken: {gaps}, Platz unbekannt", 'daten': attrs[0]['daten'],
            'cpu_s': sum(a['cpu_s'] for a in attrs) + round(time.process_time() - c0),
            'uhr_s': sum(a['uhr_s'] for a in attrs) + round(time.time() - t0)}
    append_log(log_entries(results, meta))
    update_doc()
    extra.to_csv(CSV_PATH, index=False, float_format='%.6f', lineterminator='\n')
    print(f"\nEingetragen: {2 * len(results)} Zeilen im Experiment-Log, Einzelvergleiche in {CSV_PATH}")
    return results, extra
