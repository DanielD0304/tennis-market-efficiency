"""Extrembelastung (#133), nur erfundene Zeilen."""
import numpy as np
import pandas as pd
import pytest

from src.evaluation import fatigue
from src.evaluation.fatigue_cases import CASES, cases


def _match(day, a='A', b='B', **values):
    date = pd.Timestamp('2021-01-01') + pd.Timedelta(days=day)
    row = dict(date=date, tour='atp', level='main', tourney_id='new', tourney_name='Open',
               match_date=date.strftime('%Y%m%d'), tourney_date='20210101', match_id=f'm{day}',
               player_a=a, player_b=b, label=1, score='6-3 6-4', status='completed',
               minutes=90, round='R32', market_source='ps', p_market_fair=0.6,
               w_svpt=100, w_1stWon=50, w_2ndWon=20, l_svpt=100, l_1stWon=45, l_2ndWon=15)
    return {**row, **values}


def _history(**previous):
    return [_match(-12, 'B', 'C'), _match(1, 'A', 'D', level='challenger', **previous), _match(3)]


def test_before_result_only_and_swap():
    raw = _history(minutes=180, round='F', tourney_id='old')
    first = cases(pd.DataFrame(raw))
    assert first.loc[2].tolist() == ['a', 'unknown', 'a', 'neither', 'a']
    raw[-1].update(label=0, minutes=250, score='RET', status='RET', w_1stWon=0, l_svpt=0)
    # Aktuelles Match und spätere Ergebnisse dürfen die Gruppierung nicht ändern.
    future = cases(pd.DataFrame(raw + [_match(4), _match(5)]))
    pd.testing.assert_frame_equal(first, future.loc[first.index])
    raw[-1].update(player_a='B', player_b='A', label=1)
    assert cases(pd.DataFrame(raw)).loc[2].tolist() == ['b', 'unknown', 'b', 'neither', 'b']


def test_missing_minutes_unknown_unless_another_event_is_known():
    raw = _history(minutes=np.nan)
    assert cases(pd.DataFrame(raw)).loc[2, 'recovery'] == 'unknown'
    raw[1].update(round='F', tourney_id='old')
    flags = cases(pd.DataFrame(raw))
    assert flags.loc[2, 'recovery'] == 'a' and flags.loc[2, 'marathon'] == 'unknown'
    raw[1].update(label=0)
    assert cases(pd.DataFrame(raw)).loc[2, 'title'] == 'neither'


def test_real_dates_on_both_sides_and_walkover():
    raw = _history(minutes=210)
    raw.insert(2, _match(2, status='W/O', score='W/O'))
    flags = cases(pd.DataFrame(raw))
    assert flags.index.tolist() == [3] and flags.loc[3, 'recovery'] == 'a'
    for pos in (0, 1, 3):
        for day in (None, '20210101', '20201127'):
            changed = pd.DataFrame(raw)
            changed.loc[pos, 'match_date'] = day
            assert cases(changed).loc[3].eq('unknown').all()
    raw[2].update(date=raw[1]['date'])
    raw[-1] = _match(1)
    assert cases(pd.DataFrame(raw)).loc[3].eq('unknown').all()


def test_heavy_week_and_uncertain_dates():
    rows = [_match(-5, 'B', 'X')] + [_match(d, 'A', f'C{d}') for d in (1, 3, 5, 6)] + [_match(8)]
    assert cases(pd.DataFrame(rows)).loc[5, 'week'] == 'a'  # Tag 1 zählt genau sieben Tage
    rows[1]['match_date'] = '20210101'
    assert cases(pd.DataFrame(rows)).loc[5, 'week'] == 'unknown'
    rows[-1] = _match(9)
    assert cases(pd.DataFrame(rows)).loc[5, 'recovery'] == 'neither'


def test_title_only_in_another_tournament_and_within_three_days():
    rows = _history(round='F')
    assert cases(pd.DataFrame(rows)).loc[2, 'title'] == 'neither'
    rows[1]['tourney_id'] = 'cup'
    rows[2] = _match(4)
    assert cases(pd.DataFrame(rows)).loc[2, 'title'] == 'a'
    rows[2] = _match(5)
    assert cases(pd.DataFrame(rows)).loc[2, 'title'] == 'neither'


def test_condition_is_shifted_and_requires_five_complete_previous_records():
    rows = [_match(-9, 'B', 'C')] + [_match(d, 'A', 'C') for d in range(1, 6)]
    rows += [_match(6, 'A', 'D', w_1stWon=40), _match(7)]
    # Genau zehn Prozentpunkte unter den fünf vorherigen Matches.
    assert cases(pd.DataFrame(rows)).loc[7, 'condition'] == 'a'
    rows[-2]['w_1stWon'] = 41
    assert cases(pd.DataFrame(rows)).loc[7, 'condition'] == 'neither'
    for pos in (1, 6):
        for change in ({'w_svpt': np.nan}, {'status': 'RET'}, {'w_1stWon': 101}):
            f = pd.DataFrame(rows)
            for name, value in change.items():
                f.loc[pos, name] = value
            assert cases(f).loc[7, 'condition'] == 'unknown'


def test_different_tours_and_time_limits():
    rows = _history(minutes=200)
    rows[1]['tour'] = 'wta'
    assert cases(pd.DataFrame(rows)).loc[2, 'marathon'] == 'unknown'
    assert cases(pd.DataFrame(rows + [_match(1700)])).index.tolist() == [2]
    with pytest.raises(ValueError):
        cases(pd.DataFrame(rows[::-1]))


def test_market_orientation_and_unknowns():
    frame = pd.DataFrame([_match(i + 1) for i in range(7)])
    for name in CASES:
        frame[name] = ['a', 'b', 'both', 'neither', 'unknown', 'a', 'b']
    frame['p_market'] = [0.6, 0.3, 0.2, 0.5, 0.4, 0.9, 0.3]
    frame.loc[5, 'market_source'] = 'avg'
    frame.loc[6, 'status'] = 'W/O'
    row = fatigue.market_report(frame, n_boot=20).iloc[0]
    assert row['total'] == 5 and row['n'] == 2 and row['wins'] == 1
    assert (row['both'], row['neither'], row['unknown']) == (1, 1, 1)
    assert row['mean'] == pytest.approx((0.4 - 0.7) / 2)
    assert row['blocks'] == 1 and np.isnan(row['lo'])


def test_paired_model_report_and_alignment():
    rows = pd.DataFrame(_history(minutes=200) + [_match(8)])
    flags = cases(rows)
    pred = rows.iloc[1:][fatigue.KEYS].reset_index(drop=True)
    pred['p_market'] = 0.6
    pred['p_' + fatigue.BASE] = 0.5
    for name in fatigue.VARIANTS.values():
        pred['p_' + name] = 0.6
    frame = fatigue.sample(rows, flags, pred)
    table = fatigue.model_report(frame, n_boot=20)
    one = table[(table.scope == 'sharp') & (table.case == 'recovery') & (table.group == 'one')].iloc[0]
    assert one['n'] == 1 and one['base_mean'] == 0.5
    assert one['mean'] == pytest.approx(np.log(0.5 / 0.6)) and one['gap'] == 0
    assert table.loc[(table.case == 'condition') & (table.group == 'one'), 'n'].eq(0).all()
    with pytest.raises(AssertionError):
        fatigue.sample(rows, flags, pred.iloc[::-1])


def test_existing_prediction_file_left_alone(tmp_path):
    path = tmp_path / 'already.parquet'
    path.write_bytes(b'local')
    with pytest.raises(FileExistsError):
        fatigue.measure('atp', 'fit', path)
    assert path.read_bytes() == b'local'
