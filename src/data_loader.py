"""
Lädt die Matchdaten fürs Training und den Predictor.

Die Daten selbst kommen aus src/sources/ (Sackmann-Archiv, tennis-data.co.uk, ESPN) und werden
von src/update_data.py zu data/matches.csv zusammengeführt. Hier wird nur noch gelesen und das
Schema für die Features vereinheitlicht.
"""

import hashlib
import os
from datetime import datetime, timezone

import pandas as pd
from pandas.api.types import infer_dtype, is_numeric_dtype

from .sources.common import ENTRY_SOURCE_COLUMNS, MATCHES_PATH, ODDS_COLUMNS

# Das Ziel-Schema (Sackmann-Style)
REQUIRED_STATS_COLS = [
    'w_ace', 'l_ace', 'w_df', 'l_df', 'w_svpt', 'l_svpt',
    'w_1stIn', 'l_1stIn', 'w_1stWon', 'l_1stWon', 'w_2ndWon', 'l_2ndWon',
    'w_SvGms', 'l_SvGms', 'w_bpSaved', 'l_bpSaved', 'w_bpFaced', 'l_bpFaced'
]

def enforce_schema(df):
    """Stats-Spalten als Zahlen (fehlend = 0), Rankings (fehlend = 9999), Datum als 'YYYYMMDD'."""
    for col in REQUIRED_STATS_COLS:
        if col not in df.columns:
            df[col] = 0.0
        else:
            df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0.0)

    for col in ['winner_rank', 'loser_rank']:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce').fillna(9999)

    # Spalten aus #46 nur, wenn vorhanden (ältere matches.csv haben sie nicht): Zahlen mit NaN für fehlend, Entry
    # bleibt Text. Kein Ersatzwert, context.py unterscheidet „nicht gesetzt“ von 0.
    for col in ENTRY_SOURCE_COLUMNS:
        if col in df.columns and not col.endswith('_entry'):
            df[col] = pd.to_numeric(df[col], errors='coerce')

    if 'tourney_date' in df.columns:
        dates = pd.to_datetime(df['tourney_date'].astype(str).str[:8], format='%Y%m%d', errors='coerce')
        df['tourney_date'] = dates.dt.strftime('%Y%m%d')

    # Ältere matches.csv kennen nur ATP und nur die Haupttour
    df['tour'] = df['tour'].fillna('atp') if 'tour' in df.columns else 'atp'
    df['level'] = df['level'].fillna('main') if 'level' in df.columns else 'main'
    return df


def _column(series):
    """
    Werte einer Spalte als Python-Objekte wie bei iterrows (fehlend = NaN). Texte und Daten als Liste, in der gleiche
    Werte ein Objekt sind: Arrow-Texte einzeln zu iterieren ist langsam, und geteilte Objekte sparen im Predictor
    Speicher und im Cache Platz (pickle schreibt jedes Objekt nur einmal).
    """
    if is_numeric_dtype(series):
        return series
    seen = {}
    return [seen.setdefault(v, v) for v in series.to_numpy(dtype=object).tolist()]


def records(df, columns):
    """
    Zeilen von df als Dicts, aber nur mit den vorhandenen Spalten aus columns. Gleiche Werte wie iterrows bzw.
    to_dict('records'), nur ohne den Umweg über alle Spalten (bei data/matches.csv ein Vielfaches schneller).
    """
    cols = [c for c in columns if c in df.columns]
    if not cols:
        return ({} for _ in range(len(df)))
    return (dict(zip(cols, values)) for values in zip(*(_column(df[c]) for c in cols)))


def refresh_matches(max_age_hours=24):
    """data/matches.csv aktualisieren (src/update_data.py), wenn sie älter als max_age_hours ist oder fehlt."""
    from . import update_data
    if update_data.is_stale(max_age_hours):
        try:
            update_data.update()
        except Exception as e:
            if not os.path.exists(MATCHES_PATH):
                raise
            print(f"Warning: Update fehlgeschlagen ({e}), nutze vorhandene Daten.")


def source_stamp(path, rows, before):
    """Stand der gesamten CSV beim Laden (#115). Nur der Dateiname darf ins öffentliche Log."""
    with open(path, 'rb') as f:
        digest = hashlib.file_digest(f, 'sha256').hexdigest()[:12]
    after = os.stat(path)
    if not os.path.samestat(before, after) or (before.st_mtime_ns, before.st_size) != (
            after.st_mtime_ns, after.st_size):
        raise RuntimeError(f"{path} wurde während des Ladens geändert. Messung neu starten.")
    modified = datetime.fromtimestamp(after.st_mtime, timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
    return f"{os.path.basename(path)} {modified} n={rows} sha256={digest}"


# Spalten, die auch dann Text bleiben, wenn alle Werte wie Zahlen aussehen
TEXT_COLUMNS = ('tourney_date', 'match_date', 'winner_dob', 'loser_dob', 'winner_entry', 'loser_entry')
CHUNK_ROWS = 50_000


def _wanted(df, first_year, last_year, tour):
    """Zeilen im Zeitraum und auf der Tour. Zeilen ohne Tour gelten als ATP, wie in enforce_schema."""
    year = df['tourney_date'].str[:4].astype(int)
    keep = pd.Series(True, index=df.index)
    if first_year is not None:
        keep &= year >= first_year
    if last_year is not None:
        keep &= year <= last_year
    if tour is not None and 'tour' in df.columns:
        keep &= df['tour'].eq(tour) | (df['tour'].isna() & (tour == 'atp'))
    elif tour is not None:
        keep &= tour == 'atp'
    return keep


def _block_type(column):
    """'leer' (nur fehlende Werte), 'text' oder der Zahlentyp. Text heißt in pandas 3 'str', in pandas 2 'object'."""
    if column.isna().all():
        return 'leer'
    if not is_numeric_dtype(column) and infer_dtype(column, skipna=True) == 'string':
        return 'text'
    return str(column.dtype)


def _column_type(seen):
    """
    Typ, den pandas der Spalte beim Lesen der ganzen Datei gäbe, aus den Typen ihrer Blöcke (_block_type). None, wenn
    Text und Zahlen gemischt sind oder etwas anderes als Text und Zahlen vorkommt.
    """
    types = seen - {'leer'}
    if types <= {'int64', 'float64'}:
        return 'int64' if seen == {'int64'} else 'float64'
    return _text_dtype() if types == {'text'} else None


def _text_dtype():
    """Typ von Textspalten dieser pandas-Version. Nicht astype(str): Das macht in pandas 2 aus fehlend den Text 'nan'."""
    return pd.Series(['']).dtype


def _read_rows(path, first_year=None, last_year=None, tour=None):
    """
    CSV lesen und nur die Zeilen aus _wanted behalten -> (Frame, Zeilen der ganzen Datei). Gelesen wird blockweise, damit
    nie die ganze Datei im Speicher liegt (#113). Jeder Block rät seine Spaltentypen selbst, eine Zahlenspalte ist also
    je nach Block int oder float. Am Ende gilt der Typ, den die ganze Datei ergäbe (_column_type): match_id ist ein Hash
    über Texte wie '3' oder '3.0' und legt auch die A/B-Seite fest. Lässt sich der Typ so nicht bestimmen, wird die Datei
    am Stück gelesen.
    """
    dtype = dict.fromkeys(TEXT_COLUMNS, str)
    parts, seen, rows = [], {}, 0
    with pd.read_csv(path, low_memory=False, dtype=dtype, chunksize=CHUNK_ROWS) as reader:
        for chunk in reader:
            rows += len(chunk)
            for c in chunk.columns:
                seen.setdefault(c, set()).add(_block_type(chunk[c]))
            parts.append(chunk[_wanted(chunk, first_year, last_year, tour)])
    types = {c: _text_dtype() if c in TEXT_COLUMNS else _column_type(s) for c, s in seen.items()}
    if None in types.values():
        del parts
        df = pd.read_csv(path, low_memory=False, dtype=dtype)
        return df[_wanted(df, first_year, last_year, tour)].reset_index(drop=True), len(df)
    return pd.concat(parts, ignore_index=True).astype(types), rows


def load_matches(first_year=None, last_year=None, refresh=True, max_age_hours=24, tour=None, path=None):
    """
    Gemeinsamer Datensatz aus data/matches.csv (Sackmann + tennis-data + ESPN, siehe src/update_data.py).
    Ist er älter als max_age_hours oder fehlt, wird er vorher aktualisiert.
    tour: 'atp' oder 'wta' filtert, None = beide.
    path: andere Datei gleichen Formats (lange Historie, update_data.history_paths, #53); wird nie aktualisiert.
    """
    if refresh and path is None:
        refresh_matches(max_age_hours)

    path = path or MATCHES_PATH
    before = os.stat(path)
    df, rows = _read_rows(path, first_year, last_year, tour)
    stamp = source_stamp(path, rows, before)
    df = enforce_schema(df)
    for col in ODDS_COLUMNS:
        # Ältere matches.csv haben noch keine BFE/Max-Spalten
        df[col] = pd.to_numeric(df[col], errors='coerce') if col in df.columns else float('nan')
    df.attrs['daten'] = stamp
    return df


def load_merged_data(train_years, test_year):
    """Trainings- und Testdaten (inkl. Quoten) aus dem gemeinsamen Datensatz."""
    print(f"--- Loading matches {min(train_years)}-{test_year} ---")
    return load_matches(first_year=min(train_years), last_year=test_year)
