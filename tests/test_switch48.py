"""Erfundene Einzel für #139."""
import pandas as pd
import pytest

from src.evaluation.recovery_clock import Clock
from src.evaluation.switch48 import appearances, historical_report, report
from src.sources.match_times import utc


def _match(day, event, place, a, b, **kwargs):
    date = pd.Timestamp('2022-01-01') + pd.Timedelta(days=day)
    row = dict(date=date, tour='atp', level='main', tourney_id=event, tourney_name=event,
               match_date=date.strftime('%Y%m%d'), tourney_date='20220101', location=place,
               player_a=a, player_b=b, label=1, score='6-2 6-2', status='completed',
               round='R128', market_source='ps', p_market_fair=0.6, minutes=120)
    return {**row, **kwargs}


def _run(rows, times):
    clocks = {i: Clock(utc('2022-01-' + t + 'Z'), suspended=False)
              for i, t in enumerate(times) if t}
    return appearances(pd.DataFrame(rows), clocks, set())


def test_any_round_exact_limit_and_two_sides():
    rows = [_match(1, 'a', 'West', 'A', 'C', level='itf'),
            _match(1, 'b', 'East', 'D', 'B'), _match(3, 'b', 'North', 'A', 'B')]
    times = ['02T10:00', '02T11:00', '04T12:00']
    data = _run(rows, times)
    assert data.hours.tolist() == [48, 47]
    table = report(data, 20).set_index('group')
    assert table.loc['any_change', ['n', 'matches', 'bilateral', 'delta']].tolist() == [2, 1, 1, 0]
    assert table.loc['one_observed', 'n'] == 0
    assert table.loc['city', 'n'] == 2 and table.loc['tournament', 'n'] == 1
    rows[-1].update(label=0, minutes=400, score='RET', status='RET')
    pd.testing.assert_frame_equal(data.drop(columns='won'), _run(rows, times).drop(columns='won'))
    times[-1] = '04T12:01'
    table = report(_run(rows, times), 20).set_index('group')
    assert table.loc['one_observed', 'delta'] == pytest.approx(0.6)
    assert table.loc['longer', 'n'] == 1


def test_same_city_same_day_and_no_stale_clock():
    rows = [_match(1, 'a', 'West', 'A', 'C'), _match(1, 'x', 'North', 'A', 'D', status='W/O'),
            _match(1, 'b', 'West', 'A', 'B')]
    times = ['02T10:00', None, '02T17:00']
    data = _run(rows, times)
    assert data.hours.tolist() == [5]
    assert report(data, 20).set_index('group').loc['same_city', 'n'] == 1
    rows[1]['status'] = 'completed'
    assert pd.isna(_run(rows, times).iloc[-1].hours)
    rows[1]['status'] = 'W/O'
    times[-1] = '02T11:00'
    assert pd.isna(_run(rows, times).iloc[-1].hours)
    rows[-1]['location'] = ''
    assert not _run(rows, times).iloc[-1].same
    with pytest.raises(ValueError):
        appearances(pd.DataFrame(rows + [_match(0, 'c', '', 'A', 'B')]), {}, set())


def test_six_years_uses_fixed_halves_and_excludes_holdout():
    rows, clocks = [], {}
    for year in range(2018, 2026):
        for day in (1, 2):
            date = pd.Timestamp(year, 1, day + 1)
            clocks[len(rows)] = Clock(utc(f'{year}-01-0{day + 1}T12:00Z'), suspended=False)
            rows.append(_match(day, str(day), 'West', f'A{year}', f'B{year}{day}',
                               date=date, match_date=date.strftime('%Y%m%d'), tourney_date=f'{year}0101',
                               label=int(year <= 2021)))
    matches = pd.DataFrame(rows)
    data = appearances(matches, clocks, set(), six_years=True)
    assert data.date.dt.year.tolist() == list(range(2019, 2025))
    result = historical_report(data, n_boot=50)
    primary = result.loc[result.group == 'any_change'].set_index('period')
    assert primary.loc['2019-2024', 'n'] == 6
    assert primary.loc['2019-2021', 'wins'] == 3
    assert primary.loc['2022-2024', 'wins'] == 0
    assert primary.loc['late-early', 'delta'] == pytest.approx(-1)
    dev = appearances(matches, clocks, set())
    assert dev.date.dt.year.tolist() == list(range(2021, 2025))
    assert primary.loc['2021-2024', 'delta'] == pytest.approx(report(dev, 50).iloc[0].delta)
