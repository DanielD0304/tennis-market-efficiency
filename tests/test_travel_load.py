"""Reise und Erholungsdruck (#137), ausschließlich erfundene Begegnungen."""
import math

import numpy as np
import pandas as pd
import pytest

from src.evaluation import travel, travel_load as model
from src.evaluation.recovery_clock import Clock
from src.sources.match_times import utc


def _row(day, a='Adam Amber', b='Bob Blue', **changes):
    date = pd.Timestamp('2021-01-01') + pd.Timedelta(days=day)
    row = dict(tour='atp', date=date, match_date=date.strftime('%Y%m%d'), tourney_date='20210101',
               tourney_id='old', tourney_name='Spring', tourney_ioc='GER', location='Old City', level='main',
               player_a=a, player_b=b, label=1, score='6-3 6-4', status='completed', round='R16',
               p_market_fair=0.6, market_source='ps', masked=False, minutes=120, w_svpt=90, l_svpt=90,
               w_ace=6, l_ace=8, w_df=4, l_df=2)
    return {**row, **changes}


def _rows():
    return [_row(-12, a='Bob Blue', b='Fred Fig', tourney_id='past'),
            _row(1, b='Colin Coal'), _row(2, b='Dave Dove', w_svpt=70),
            _row(3, b='Eve Elm', round='SF', label=0),
            _row(4, b='Guy Grey', status='W/O', tourney_id='next'),
            _row(5, tourney_id='next', location='Another City')]


def _build(rows, missing=None, override=None):
    df = pd.DataFrame(rows)
    trips = travel.returns(df, {}, first_year=2015, with_keys=True)
    clocks = {i: Clock(utc(d.strftime('%Y-%m-%dT12:00Z')), suspended=False)
              for i, d in enumerate(df.date) if i != missing}
    clocks.update(override or {})
    return model.features(df, trips, clocks).iloc[-1]


def test_two_roles_and_strictly_prior_personal_effect():
    rows = _rows()
    result = _build(rows)
    assert result.stage == 'semi' and result.days == 2 and result.hours == 46
    assert result.points == 160 and result.intensity == pytest.approx(math.sqrt(160 / 150))
    # Zwei frühere Beobachtungen, nach hoher Last +0,4 und nach normaler Last -0,6.
    assert result.support and result.tolerance == pytest.approx(0.5 / 12.5)
    rows[-1].update(player_a='Bob Blue', player_b='Adam Amber', p_market_fair=0.4, label=0)
    pd.testing.assert_series_equal(_build(rows), result)
    rows[-1].update(label=1, minutes=300, w_svpt=123, score='RET', status='RET', masked=True)
    late = Clock(utc('2021-01-06T12:00Z'), utc('2021-01-09T01:00Z'), suspended=True)
    changed = _build(rows + [_row(8, b='Jim Jet', tourney_id='next')], override={5: late})
    pd.testing.assert_series_equal(changed.drop('won'), result.drop('won'))
    assert changed.won != result.won


def test_last_played_match_must_itself_have_statistics_and_clock():
    rows = _rows()
    assert math.isnan(_build(rows, missing=3).hours)
    assert math.isnan(_build(rows, missing=5).hours)
    assert not _build(rows, missing=1).support
    assert _build(rows, missing=1).tolerance == 0
    for changes in (dict(w_ace=np.nan), dict(l_df=-1), dict(l_svpt=0), dict(minutes=0), dict(w_ace=100)):
        assert math.isnan(_build(rows[:3] + [{**rows[3], **changes}] + rows[4:]).intensity)
    rows[3]['masked'] = True
    assert _build(rows).masked
    assert model.tolerance([(True, 0.4), (True, -0.3)]) == (0, False)


def _sample():
    dates = pd.to_datetime(['2020-07-01', '2020-10-10', '2021-01-30', '2021-02-01',
                            '2021-04-04', '2021-04-07', '2021-07-01', '2021-12-01'])
    frame = pd.DataFrame(dict(tour='atp', date=dates, tourney_name='Spring', won=[0, 0, 1, 1, 0, 1, 1, 0],
                              expected=0.7, stage=['earlier'] * 2 + ['semi', 'runner_up', 'champion'] * 2,
                              origin='a', destination='b', days=[2, 1, 2, 2, 1, 2, 5, 2],
                              intensity=1., points=160, hours=[24, 42, 48, 48, 24, 60, 110, np.nan],
                              tolerance=-0.05, support=True, masked=[True, False] * 4))
    return model.design(frame, {'a': (0., 0.), 'b': (12., 0.)})


def test_quarterly_market_offset_cannot_see_same_quarter_or_future():
    data = _sample()
    assert data.loc[2, 'burden'] == pytest.approx(math.log1p(data.km[2] / 1000) * 2 ** (-48 / 36))
    assert data.loc[2, 'personal'] == -data.loc[2, 'burden']
    pred = model.predict(data)
    assert pred.index.tolist() == [2, 3, 4, 5, 6]
    assert pred.full[2] < pred.market[2]
    first = model.predict(data.iloc[2:4])
    np.testing.assert_allclose(first.full, first.market)
    data.loc[2:, 'won'] = 1 - data.loc[2:, 'won']
    updated = model.predict(data)
    np.testing.assert_allclose(pred.full[:2], updated.full[:2])
    assert pred.full[4] != updated.full[4]
    data.loc[3, 'tour'] = 'wta'
    with pytest.raises(ValueError):
        model.predict(data)


def test_same_sample_counts_missing_and_extreme_trips():
    summary = model.report(_sample(), n_boot=50)
    short = summary.loc[summary.group == 'short']
    assert short.eligible.tolist() == [5] * 4
    assert short.n.tolist() == [4, 4, 4, 3]
    assert short.after_mask.tolist() == [2] * 4
    assert summary.loc[summary.group == 'week', 'n'].tolist() == [5, 5, 5, 3]
    assert short.delta.iloc[-1] == pytest.approx(2 / 3 - 0.7)
    absent = model.report(_sample().assign(hours=np.nan, pressure=np.nan), n_boot=50)
    assert not absent.n.any() and absent.delta.isna().all()
