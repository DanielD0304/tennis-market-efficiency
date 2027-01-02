"""
Preise von Valuebetennis (#188) an unsere Matches hängen, für #195. Nur lesen: data/matches.csv und die Messlatte der
Haupttour (SHARP_SOURCES) bleiben unberührt.

Verknüpft wird auf den Rohzeilen vor den Live-Lücken, weil die Suche den Spielstand als Beleg nutzt. Der Schlüssel zum
vorbereiteten Frame ist dieselbe match_id wie in predictors.prepare_matches.
"""
import json

import numpy as np
import pandas as pd

from ..data_loader import records
from .predictors import MATCH_ID_COLUMNS, match_id, power_fair
from .vbt_audit import LOCAL, YEARS, VBT_DIR, assign, load_vbt, snapshots, vbt_rows

SOURCE = 'vbt'
PRICES = ['open_w', 'open_l', 'close_w', 'close_l']


def latest():
    """Neuester Ladetag oder Abbruch mit dem Befehl zum Laden."""
    found = snapshots(VBT_DIR)
    if not found:
        raise SystemExit("Keine Valuebetennis-Daten, zuerst `python -m src.evaluation.vbt_audit --download`")
    return found[-1]


def stand():
    """Ladetag und Prüfsummen-Präfixe je Jahr fürs Log."""
    folder = latest()
    files = json.loads((folder / 'manifest.json').read_text(encoding='utf-8'))['files']
    return f"vbt {folder.name} " + ' '.join(f"{y}={f['sha256'][:12]}" for y, f in sorted(files.items()))


def match_ids(raw):
    """match_id wie in predictors.prepare_matches (dort wird match_num erst zur Zahl)."""
    frame = raw[[c for c in MATCH_ID_COLUMNS if c in raw.columns]].copy()
    frame['match_num'] = pd.to_numeric(frame['match_num'], errors='coerce').fillna(0)
    return [match_id(r) for r in records(frame, MATCH_ID_COLUMNS)]


def link(raw, vbt, tour):
    """
    Rohzeilen einer Tour (Sieger/Verlierer-Sicht) -> Tabelle mit match_id und PRICES in Sieger/Verlierer-Sicht.
    Ohne Zeilen, bei denen die Quellen verschiedene Sieger nennen oder sich mehrere Matches eine Anbieterzeile teilen.
    """
    year = pd.to_numeric(raw['tourney_date'].astype(str).str[:4], errors='coerce')
    part = raw[year.between(min(YEARS), max(YEARS)).to_numpy()]
    text = part.reindex(columns=LOCAL).astype(object)
    local = text.where(text.notna(), '').astype(str).to_dict('records')
    pairs = assign(local, vbt_rows(vbt[vbt['genre'] == tour]))
    out = pd.DataFrame({'match_id': match_ids(part), 'pos': pairs['pos'].to_numpy(), 'same': pairs['same'].to_numpy()})
    hit = out['pos'].ge(0) & out['same'].eq(True) & ~out.duplicated('pos', keep=False) \
        & ~out.duplicated('match_id', keep=False)
    out = out[hit].reset_index(drop=True)
    source = vbt.loc[out['pos'], ['ouverture_w', 'ouverture_l', 'cloture_w', 'cloture_l']]
    out[PRICES] = source.to_numpy(float)
    return out[['match_id', *PRICES]]


def attach(matches, prices):
    """
    Vorbereiteter Frame -> Kopie, deren Marktpreis der Schlusskurs des Anbieters ist (p_market_fair, market_source),
    dazu p_open. Ohne Schlusskurs bleibt der Preis leer, es gibt keinen Ersatz aus einer anderen Quelle.
    """
    known = prices.set_index('match_id')
    missing = known.index.difference(matches['match_id'])
    if len(missing):
        raise ValueError(f"{len(missing)} verknüpfte Matches fehlen im vorbereiteten Frame, match_id passt nicht")
    p = known.reindex(matches['match_id'])
    a_won = matches['label'].to_numpy() == 1
    out = matches.copy(deep=False)  # nur neue Spalten, der Frame selbst bleibt unverändert
    for kind, name in (('close', 'p_market_fair'), ('open', 'p_open')):
        w, l = p[f'{kind}_w'].to_numpy(float), p[f'{kind}_l'].to_numpy(float)
        out[name] = power_fair(np.where(a_won, w, l), np.where(a_won, l, w))
    out['market_source'] = np.where(np.isfinite(out['p_market_fair']), SOURCE, 'none')
    return out


def load_prices(raw, tour):
    """Verknüpfte Preise einer Tour aus dem neuesten Ladetag."""
    return link(raw, load_vbt(latest()), tour)
