"""
Rundenangabe der abgerechneten ITF-Märkte von Kalshi (#160): einmal laden, nur Texte, keine Preise.

    python -m src.odds.rounds       # -> data/odds/history/kalshi_rounds.parquet

Ein weiterer Lauf lädt alles neu und ersetzt die Datei. history.py speichert die Runde nicht, sie steht nur im Regeltext
('... match in the 2026 M25 Alpha Semifinal ...'). Vorsicht: Bei ITF heißen auch Qualifikationsspiele 'Round of 64', 'Round
of 32' oder 'Round of 16'. Erst sources/round_audit.py trennt sie vom Hauptfeld. Die Angabe geht deshalb nicht in
data/matches.csv.
"""
import os
import re

import pandas as pd

from . import kalshi
from .http import JsonClient
from .schema import HISTORY_DIR

SERIES = ('KXITFMATCH', 'KXITFWMATCH')
PATH = os.path.join(HISTORY_DIR, 'kalshi_rounds.parquet')
LABELS = {'round of 64': 'R64', 'round of 32': 'R32', 'round of 16': 'R16', 'quarterfinal': 'QF', 'semifinal': 'SF',
          'final': 'F'}
_ROUND = re.compile(rf"\b({'|'.join(LABELS)})(?: after a ball has been played)?, then the market", re.I)


def round_label(text):
    """Regeltext -> Bezeichnung von Kalshi (R64 bis F), 'Q' für eine ausdrückliche Qualifikation, sonst ''."""
    found = _ROUND.search(text or '')
    if found:
        return LABELS[found[1].lower()]
    return 'Q' if re.search(r'\bqualif', text or '', re.I) else ''


def load(client):
    """Event -> Regeltext. Beide Märkte eines Matches tragen dieselbe Runde, einer genügt."""
    out = {}
    for series in SERIES:
        for path, extra in (('/historical/markets', {}), ('/markets', {'status': 'settled'})):
            for m in kalshi.paginate(client, path, 'markets', {'series_ticker': series, 'limit': 1000, **extra}):
                if not out.get(m['event_ticker']):
                    out[m['event_ticker']] = m.get('rules_primary') or ''
    return out


def main():
    texts = load(JsonClient())
    df = pd.DataFrame({'event_id': list(texts), 'text': list(texts.values())})
    df['label'] = df['text'].map(round_label)
    os.makedirs(os.path.dirname(PATH), exist_ok=True)
    df.to_parquet(PATH, index=False)
    print(f"{len(df)} Matches -> {PATH}, Bezeichnungen: {df['label'].value_counts().to_dict()}")


if __name__ == '__main__':
    main()
