"""Blockweises Lesen in data_loader (#113): dieselben Zeilen, Werte und Typen wie beim Lesen der ganzen Datei."""
import numpy as np
import pandas as pd
import pytest

from src import data_loader
from src.evaluation.predictors import MATCH_ID_COLUMNS, match_id

# Die Option stellt die Textspalten von pandas 2 nach; pandas 3 meldet sie als veraltet
pytestmark = pytest.mark.filterwarnings("ignore:The 'future.infer_string' option")


def whole(path, first=None, last=None, tour=None):
    """Referenz: ganze Datei auf einmal lesen, dann filtern (Stand vor #113)."""
    df = pd.read_csv(path, low_memory=False, dtype=dict.fromkeys(data_loader.TEXT_COLUMNS, str))
    year = df['tourney_date'].str[:4].astype(int)
    keep = (year >= (first or 0)) & (year <= (last or 9999))
    if tour is not None:
        keep &= df['tour'].fillna('atp') == tour if 'tour' in df else tour == 'atp'
    return df[keep].reset_index(drop=True), len(df)


@pytest.fixture(params=['str', 'object'])
def path(request, tmp_path, monkeypatch):
    """
    60 Zeilen in Blöcken zu 7; mehrere Spalten sehen je Block nach einem anderen Typ aus. Jeder Test läuft mit den
    Textspalten von pandas 3 ('str') und von pandas 2 ('object').
    """
    if request.param == 'str' and pd.Series(['']).dtype == object:
        pytest.skip("pandas 2 kennt nur object")
    monkeypatch.setattr(data_loader, 'CHUNK_ROWS', 7)
    n, i = 60, np.arange(60)
    df = pd.DataFrame({
        'tour': np.where(i % 3 == 0, 'wta', 'atp'), 'tourney_id': [f'2019-{k}' for k in i],
        'tourney_date': [f'{2018 + k // 20}0105' for k in i], 'tourney_name': 'Open', 'round': 'R32',
        'winner_name': [f'W{k}' for k in i], 'loser_name': [f'L{k}' for k in i],
        'match_num': [str(k) for k in i],       # nur in einer WTA-Zeile leer, die ganze Spalte ist trotzdem float
        'best_of': 3,                           # überall ganzzahlig
        'minutes': ['' if k < 14 else '90' if k < 40 else '90.5' for k in i],   # Blöcke: leer, int, float
        'winner_ht': ['' if 21 <= k < 28 else '190' for k in i],                # ein Block leer, sonst int: float
        'court': ['' if k < 30 else 'Indoor' for k in i],                       # Blöcke: leer, Text
        'location': '',                         # nirgends ein Wert
        'winner_dob': '01020304', 'winner_entry': ['' if k < 30 else '7' for k in i]})
    df.loc[33, 'match_num'] = ''
    df.loc[[3, 51], 'tour'] = ''                # sonst WTA, ohne Angabe gilt ATP
    file = tmp_path / 'matches.csv'
    df.to_csv(file, index=False)
    assert len(df) == n
    with pd.option_context('future.infer_string', request.param == 'str'):
        assert pd.Series(['']).dtype == request.param
        yield file


@pytest.mark.parametrize('args', [(None, None, None), (None, None, 'atp'), (None, None, 'wta'), (2019, None, 'atp'),
                                  (2019, 2019, 'wta'), (2018, 2018, 'atp'), (2030, None, 'atp')])
def test_chunks_equal_whole_file(path, args):
    got, rows = data_loader._read_rows(path, *args)
    want, n = whole(path, *args)
    assert rows == n == 60
    pd.testing.assert_frame_equal(got, want, check_exact=True)


def test_match_ids_do_not_depend_on_chunks(path, monkeypatch):
    """match_num '3' oder '3.0' ergibt eine andere match_id und damit eine andere A/B-Seite."""
    def ids():
        df = data_loader.load_matches(path=path, tour='atp')
        assert df['match_num'].dtype == 'float64' and df['best_of'].dtype == 'int64'
        return [match_id(r) for r in data_loader.records(df, MATCH_ID_COLUMNS)]
    small = ids()
    monkeypatch.setattr(data_loader, 'CHUNK_ROWS', 1000)
    assert small == ids()


@pytest.mark.parametrize('values', [['5' if k < 30 else 'A' for k in range(60)],         # erst Zahl, dann Text
                                    ['True' if k % 2 else 'False' for k in range(60)],   # weder Zahl noch Text
                                    ['' if k % 3 == 0 else 'True' for k in range(60)]])  # ebenso, mit Lücken
def test_unclear_type_reads_whole_file(path, values):
    pd.read_csv(path, dtype=str, keep_default_na=False).assign(tourney_level=values).to_csv(path, index=False)
    got, rows = data_loader._read_rows(path, 2019, None, 'atp')
    want, n = whole(path, 2019, None, 'atp')
    assert rows == n
    pd.testing.assert_frame_equal(got, want, check_exact=True)


def test_file_is_never_read_at_once(path, monkeypatch):
    read = pd.read_csv

    def chunks_only(*args, **kwargs):
        assert kwargs.get('chunksize') == 7
        return read(*args, **kwargs)
    monkeypatch.setattr(pd, 'read_csv', chunks_only)
    assert len(data_loader.load_matches(path=path, tour='atp')) == 42


def test_old_file_without_tour_and_empty_file(tmp_path):
    file = tmp_path / 'alt.csv'
    file.write_text('tourney_date,winner_name\n20190101,a\n20200101,b\n')
    assert len(data_loader.load_matches(path=file, tour='atp', first_year=2020)) == 1
    assert data_loader.load_matches(path=file, tour='wta').empty
    file.write_text('tourney_date,winner_name\n')
    assert data_loader.load_matches(path=file, tour='atp').empty
