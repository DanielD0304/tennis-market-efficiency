"""Punktdiagnose #147. Alle Namen, Daten und Statistiken sind erfunden."""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from src.evaluation import serve_points as sp
from src.models.serve_interaction import Match, ServeInteraction


def _row(date, **updates):
    values = dict(tour='atp', date=pd.Timestamp(date), tourney_name='Test', surface='Hard',
                  match_date=date.replace('-', ''), tourney_date='20200101', location='Old Town',
                  player_a='Alex Alpha', player_b='Ben Beta', label=1, status='completed', masked=False,
                  w_svpt=50, w_1stIn=30, w_1stWon=20, w_2ndWon=12, w_ace=5, w_df=1,
                  l_svpt=60, l_1stIn=40, l_1stWon=24, l_2ndWon=10, l_ace=2, l_df=3)
    return {**values, **updates}


def test_only_verified_dates_and_valid_complete_stats():
    opening = _row('2020-01-01')
    rows = [opening, _row('2020-01-02', label=0), _row('2020-01-03', w_ace=np.nan),
            _row('2020-01-04', l_df=-1), _row('2020-01-05', w_1stWon=2.5),
            _row('2020-01-06', status='RET'), _row('2020-01-07', match_date='20200102')]
    df = pd.DataFrame(rows)
    only = sp.observations(df, set())
    assert len(only) == 1
    m = only.match.iloc[0]
    assert (m.won_a, m.total_a, m.won_b, m.total_b) == (34, 60, 32, 50)
    archive = sp.travel.confirmed_dates([{**opening, 'winner_name': 'Ben Beta', 'loser_name': 'Alex Alpha'}])
    assert len(sp.observations(df, archive)) == 2
    assert len(sp.observations(pd.DataFrame([opening] + rows), archive)) == 1


def test_walk_only_earlier_unmasked_training_and_no_test_update():
    data = sp.observations(pd.DataFrame([
        _row('2020-01-15', player_b='Chris Coin'), _row('2020-04-04', player_a='Dave Dove'),
        _row('2020-12-11'),  # genau 21 Tage vor Quartalsbeginn
        _row('2021-01-02', masked=True), _row('2021-02-04', player_b='Eve Elm'),
        _row('2021-04-01'), _row('2025-01-02')]), set())
    q1, q2 = list(sp.walk(data))
    assert q1.new.tolist() == [True, False]
    assert q2.new.tolist() == [False]
    # Geänderte Zielwerte dürfen nur den eigenen Verlust ändern. Die maskierte Zeile
    # bleibt auch beim späteren Refit ausgeschlossen.
    data.at[3, 'match'] = replace(data.at[3, 'match'], won_a=0)
    first, second = list(sp.walk(data))
    assert first.full.iloc[0] != q1.full.iloc[0]
    pd.testing.assert_frame_equal(q1.iloc[1:], first.iloc[1:])
    pd.testing.assert_frame_equal(q2, second)
    data.at[3, 'masked'] = False
    assert list(sp.walk(data))[1].full.iloc[0] != q2.full.iloc[0]


def test_unequal_lengths_and_paired_intervals():
    frame = pd.DataFrame(dict(tour='wta', tourney_name='Test', player_a='Ada', player_b='Bea',
                              date=pd.to_datetime(['2021-01-02', '2021-04-01']), quarter=['Q1', 'Q2'],
                              new=[True, False], points=[100, 200], full=[65., 120.], strength=[64., 127.],
                              without=[65., 120.], profile=[66., 122.]))
    rows = pd.DataFrame(sp.report(frame, n_boot=100))
    result = rows.loc[rows.reference.eq('strength')].iloc[0]
    assert result.delta == pytest.approx(-6 / 300)
    assert result.lo <= result.delta <= result.hi and result.better == 1
    assert rows.loc[rows.group.eq('new'), 'lo'].isna().all()
    assert rows.loc[rows.reference.eq('without'), 'delta'].eq(0).all()


def test_scaling_preserves_fit_on_strength_problem():
    train = [Match(i, 'A', 'B', 'Hard', 39, 50, 20, 50) for i in range(1, 21)]
    plain = ServeInteraction(0).fit(train, 21)
    scaled = ServeInteraction(0).fit(train, 21, precondition=True)
    assert plain.predict('A', 'B', 'Hard', 21) == pytest.approx(scaled.predict('A', 'B', 'Hard', 21), abs=1e-6)
