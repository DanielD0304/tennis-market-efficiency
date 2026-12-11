"""
Prediction-Market-Preise (Polymarket, Kalshi): Historie laden und lesen, Matching gegen matches.csv, Auswertung.
Grundlage für den Timing-Backtest (#64).

    python -m src.odds.history   # historische Polymarket- und Kalshi-Preise nachladen
    python -m src.odds.report    # Kalibrierung der PM-Closing-Preise

Der Collector für Live-Snapshots (Polymarket, Kalshi, Odds API, Soft-Books) und das Paper-Trading liegen seit #94
auf dem Tag betting-frozen.
"""
