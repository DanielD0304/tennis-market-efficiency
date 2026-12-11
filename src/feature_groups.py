"""
Zusatzgruppen für gbdt-Varianten ('gbdt.<gruppe>.<gruppe>', siehe models/gbdt.py und evaluation/experiment.py).

GROUPS ordnet jeder Gruppe ihre Spalten zu, in fester Reihenfolge. Noch leer: Die Gruppen serve, form, elox und market
liegen auf dem Branch claude/gbdt-features und kommen mit #47 (dort auch der Zustand, der sie Match für Match aufbaut,
und der Leakage-Test in tests/test_features.py).
"""

GROUPS = {}


def normalize_groups(groups):
    """Gruppen ohne Doppelte in der Reihenfolge von GROUPS. Unbekannte Gruppen -> ValueError."""
    groups = [g.strip() for g in groups if g and g.strip()]
    unknown = [g for g in groups if g not in GROUPS]
    if unknown:
        known = ', '.join(GROUPS) or 'noch keine, siehe #47'
        raise ValueError(f"Unbekannte Feature-Gruppe {', '.join(unknown)} (bekannt: {known})")
    return tuple(g for g in GROUPS if g in groups)


def group_columns(groups):
    """Spalten der Gruppen in fester Reihenfolge."""
    return [c for g in normalize_groups(groups) for c in GROUPS[g]]
