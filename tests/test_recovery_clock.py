"""UTC-Zuordnung und strikte Trennung der Zeitquellen (#137), ausschließlich erfundene Daten."""
import math

import pandas as pd
import pytest

from src.evaluation.recovery_clock import Clock, elapsed, link_archive, verified_times
from src.sources.match_times import SINGLES, extract, utc


def _entry(**changes):
    entry = dict(id='abc', players=['Éric Ever', 'Bob Blue'], start='2021-01-02T11:00Z',
                 valid=True, suspended=False, has_end=False)
    return {**entry, **changes}


def _frame(day='2021-01-02'):
    return pd.DataFrame([dict(player_a='Bob Blue', player_b='Eric Ever', date=pd.Timestamp(day), match_id='abc')])


def test_archive_keeps_neither_winner_order_nor_end_of_event():
    players = [{'athlete': {'displayName': name}, 'winner': won}
               for name, won in [('Éric Ever', True), ('Bob Blue', False)]]
    match = dict(id='abc', startDate='2021-01-02T12:00+01:00', timeValid=True,
                 wasSuspended=False, competitors=players)
    group = dict(grouping={'displayName': SINGLES['atp']}, competitions=[match])
    board = dict(events=[dict(endDate='2021-01-10T02:00Z', groupings=[group])])
    data = list(extract(board, 'atp'))
    assert data == [_entry(players=['Bob Blue', 'Éric Ever'], start='2021-01-02T11:00:00+00:00')]
    assert not list(extract(board, 'wta'))
    match['startDate'] = '2025-01-02T11:00Z'
    assert not list(extract(board, 'atp'))


def test_unique_clock_rejects_conflicts_and_reuse():
    frame = _frame()
    assert link_archive(frame, [_entry(), _entry()])[0].start == utc('2021-01-02T11:00Z')
    assert not link_archive(frame, [_entry(), _entry(id='def')])
    assert not link_archive(frame, [_entry(), _entry(start='2021-01-02T12:00Z')])
    assert not link_archive(pd.concat([frame, frame]), [_entry()])
    assert link_archive(pd.concat([frame, _frame('2021-01-03')]), [_entry()]) == link_archive(frame, [_entry()])
    conflicting = link_archive(frame, [_entry(), _entry(suspended=True)])
    assert conflicting[0].suspended is None and conflicting[0].start == utc('2021-01-02T11:00Z')
    assert not link_archive(frame, [_entry(valid=False)])
    assert not link_archive(frame, [_entry(players=['Elena Ever', 'Bob Blue'])])
    assert not link_archive(frame, [_entry(start='2021-01-02T11:00')])
    assert not link_archive(_frame('2018-06-30'), [_entry(start='2018-06-30T04:00Z')])
    assert link_archive(_frame('2018-07-01'), [_entry(start='2018-07-01T04:00Z')])


@pytest.mark.parametrize('start,ok', [('2021-01-01T09:59Z', False), ('2021-01-01T10:00Z', True),
                                      ('2021-01-03T11:59Z', True), ('2021-01-03T12:00Z', False)])
def test_possible_local_day(start, ok):
    assert bool(link_archive(_frame(), [_entry(start=start)])) is ok


def test_elapsed_ignores_current_end_and_current_suspension():
    start = utc('2021-01-01T11:00Z')
    end = utc('2021-01-01T16:30Z')
    cur = Clock(utc('2021-01-02T12:00+01:00'), suspended=True)
    prev = Clock(start, end, False)
    assert elapsed(prev, cur, 120, verified=True) == 18.5
    assert elapsed(prev, cur, 120, verified=False) == 22
    assert math.isnan(elapsed(Clock(start, suspended=False), cur, 120, verified=True))
    for prior in (None, Clock(start), Clock(start, end, True)):
        assert math.isnan(elapsed(prior, cur, 120, verified=False))
    for minutes in (math.nan, 0, -5, 1441):
        assert math.isnan(elapsed(prev, cur, minutes, verified=False))


def test_verified_requires_explicit_offset_and_unique_key(tmp_path):
    path = tmp_path / 'clock.csv'
    head = 'tour,match_id,start_utc,end_utc\n'
    line = 'atp,abc,2021-01-02T11:00Z,2021-01-02T15:15Z\n'
    path.write_text(head + line)
    assert verified_times(_frame(), 'atp', path)[0].end == utc('2021-01-02T15:15Z')
    assert not verified_times(_frame(), 'wta', path)
    assert not verified_times(_frame('2021-02-02'), 'atp', path)
    path.write_text(head + 'atp,abc,2021-01-02T11:00Z,\n')
    assert verified_times(_frame(), 'atp', path)[0].end is None
    for bad in (line + line, line.replace('11:00Z', '11:00'), line.replace('15:15Z', '09:00Z')):
        path.write_text(head + bad)
        with pytest.raises(ValueError):
            verified_times(_frame(), 'atp', path)
