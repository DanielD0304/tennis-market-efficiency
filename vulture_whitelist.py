"""
Whitelist für vulture (#93): Namen, die vulture als ungenutzt meldet, die aber bleiben sollen.

    vulture src vulture_whitelist.py --min-confidence 80

Jeder Eintrag mit Begründung. Die Datei wird nie importiert, sie zählt für vulture nur als Verwendung.
Die Felder hier meldet vulture erst ab --min-confidence 60; sie stehen trotzdem drin, damit die Prüfung
nach #93 dokumentiert ist und eine schärfere Schwelle nicht an ihnen hängen bleibt.
"""
from src.predict import Prediction
from src.score import Score

# Ergebnis-Schema von MatchPredictor.predict: Zahl der bisherigen Matches je Spieler, für Aufrufer und Debugging
# (Datenbasis der Vorhersage). Wird gesetzt, aber in main nicht gelesen.
Prediction.n_matches_a
Prediction.n_matches_b

# Ausgabe-Schema des Score-Parsers (siehe Docstring von src/score.py, Notation '[10-8]' und 'W/O'), von
# tests/test_score.py geprüft. Kein Feature liest sie bisher; walkover erkennt elo/features über is_walkover.
Score.match_tiebreak
Score.walkover
