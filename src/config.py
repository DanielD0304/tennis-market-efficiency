"""
Gemeinsame Einstellungen für Datenbasis, Backtest und Live-Vorhersage.
"""
from dataclasses import dataclass


@dataclass
class Config:
    data_years_start: int = 2015  # Ab diesem Jahr werden Matches geladen (Historie für Elo und Fits)
    test_year: int = 2025  # Standard-Ende des Backtests (python -m src.evaluation.backtest ohne --end)

    # Live-Modell für predict.MatchPredictor.predict_proba: gbdt oder elo2. Laut Backtest 2020-2026
    # (PR #10) ist gbdt das beste Einzelmodell auf allen Matches (ATP 0,6089, WTA 0,6093 Log Loss). Braucht
    # models/gbdt_<tour>.pkl: python -m src.models.gbdt --tour atp (und --tour wta)
    live_model: str = 'gbdt'


default_config = Config()
