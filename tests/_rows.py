"""Gemeinsame Helfer für erfundene Match-Zeilen im gemeinsamen Schema und CSV-Dateien (test_tml, test_levels)."""
import csv
import os


def match_row(source, w, l, day, tourney_id, tourney_name, **kw):
    """Pflichtfelder einer Zeile; alles Weitere (surface, tourney_level, round, ...) nur, wenn der Aufrufer es setzt."""
    return {'tour': 'atp', 'level': 'main', 'tourney_id': tourney_id, 'tourney_name': tourney_name,
            'tourney_date': day, 'match_date': day, 'winner_name': w, 'loser_name': l, 'status': 'completed',
            'source': source, **kw}


def write_csv(path, rows, header):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=header)
        w.writeheader()
        w.writerows(rows)
