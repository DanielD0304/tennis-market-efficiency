"""Wechsel zum nächsten Turnier, ausschließlich erfundene Begegnungen (#135)."""
import math

import numpy as np
import pandas as pd
import pytest

from src.evaluation import travel
from src.evaluation.venues_geo import city, distance, resolve


def _row(day, a='Adam Amber', b='Bob Blue', **opts):
    date = pd.Timestamp('2021-01-01') + pd.Timedelta(days=day)
    r = dict(date=date, tour='atp', level='main', tourney_id='new', tourney_name='Spring',
             match_date=date.strftime('%Y%m%d'), tourney_date='20210101', location='New Place',
             tourney_ioc='GER', player_a=a, player_b=b, label=1, score='6-3 6-4', status='completed',
             round='R32', market_source='ps', p_market_fair=0.6)
    return {**r, **opts}


def _rows(stage='SF', won=0, gap=3):
    return [_row(-14, 'Bob Blue', 'Colin Coat', tourney_id='past'),
            _row(1, b='Dave Dove', round=stage, label=won, tourney_id='old',
                 location='Old Town', tourney_ioc='FRA'), _row(1 + gap)]


def _run(rows, archive=()):
    return travel.returns(pd.DataFrame(rows), {'atp': travel.confirmed_dates(archive)})


@pytest.mark.parametrize('rnd,won,group', [('SF', 0, 'semi'), ('F', 0, 'runner_up'),
                                           ('F', 1, 'champion'), ('QF', 0, 'earlier')])
def test_exit_and_current_outcome_do_not_mix(rnd, won, group):
    rows = _rows(rnd, won)
    first = _run(rows)
    assert first['stage'].tolist() == [group]
    assert first.loc[0, 'days'] == 3 and first.loc[0, 'move'] == 'different'
    assert first.loc[0, 'country_change'] == 'different' and first.loc[0, 'strict']
    rows[-1].update(label=0, status='RET', score='RET')
    # Weder das aktuelle Ergebnis noch ein späteres Match ändern die Einteilung.
    other = _run(rows + [_row(6)])
    pd.testing.assert_frame_equal(first.drop(columns='won'), other.drop(columns='won'))
    assert other.won.tolist() == [0]


def test_both_sides_symmetric_and_two_late_returns_are_excluded():
    rows = _rows()
    rows[-1].update(player_b='Adam Amber', player_a='Bob Blue', label=0, p_market_fair=0.4)
    pd.testing.assert_frame_equal(_run(rows), _run(_rows()))
    rows.insert(2, _row(2, 'Bob Blue', 'Tim Tiger', tourney_id='cup', round='F'))
    assert _run(rows).empty
    rows[2].update(round='QF', label=0)
    assert _run(rows)['stage'].tolist() == ['semi']


def test_first_played_match_and_other_levels():
    rows = _rows()
    rows.insert(2, _row(2, b='Guy Grey', status='W/O'))
    assert _run(rows)['stage'].tolist() == ['semi']
    rows[2].update(status='completed', level='challenger')
    assert _run(rows).empty
    rows[2].update(tour='wta')
    assert _run(rows)['stage'].tolist() == ['semi']
    rows[-1].update(tourney_id='old')
    assert _run(rows).empty
    rows = _rows()
    rows.insert(1, _row(-1, b='Joe Jet'))
    assert _run(rows).empty


def test_archive_is_date_pair_and_location_specific_without_winner_direction():
    rows = _rows()
    rows[-1]['tourney_date'] = rows[-1]['match_date']
    archive = dict(match_date=rows[-1]['match_date'], location='NEW PLACE ',
                   winner_name='Blue B.', loser_name='Amber A.')
    assert _run(rows).empty
    assert _run(rows, [archive]).strict.tolist() == [False]
    assert _run(rows, [archive, archive]).empty
    assert _run(rows + [rows[-1]], [archive]).empty
    for changes in (dict(location='Other'), dict(match_date='20210106'), dict(loser_name='Cane C.')):
        assert _run(rows, [{**archive, **changes}]).empty
    rows[1]['match_date'] = None
    assert _run(rows, [archive]).empty


def test_unknown_dates_walkovers_and_other_prices():
    for changes in (dict(match_date='20210104'), dict(status='W/O'), dict(market_source='avg'),
                    dict(p_market_fair=np.nan), dict(tourney_id=None)):
        rows = _rows()
        rows[-1].update(changes)
        assert _run(rows).empty
    for gap in (0, 8, 1600):
        assert _run(_rows(gap=gap)).empty
    assert _run(_rows('SF', 1)).empty
    with pytest.raises(ValueError):
        _run(_rows()[::-1])


def test_geography_keeps_country_and_distance_separate():
    assert city('Néw-place ') == city('New Place')
    assert city(None) == ''
    assert math.isnan(distance(None, (0, 0)))
    assert distance((0, 179), (0, -179)) == pytest.approx(222.39, abs=0.01)
    assert distance((0, 0), (0, 0)) == 0
    near = _run(_rows())
    coords = {('FRA', 'oldtown'): (0, 0), ('GER', 'newplace'): (0, 1)}
    cuts = travel.groups(near, coords)
    assert cuts['loss_under_1000'].all() and cuts['loss_abroad'].all()
    assert travel.groups(near, {})['loss_unknown_km'].all()
    for location, name in [(None, 'loss_unknown_city'), ('Old Town', 'loss_same_city')]:
        rows = _rows()
        rows[-1].update(location=location, tourney_ioc='FRA')
        assert travel.groups(_run(rows), {})[name].all()


def test_no_guess_for_ambiguous_city():
    class Gazetteer:
        @staticmethod
        def get_countries():
            return {'FR': {'iso3': 'FRA'}}

        @staticmethod
        def get_cities():
            return {i: dict(geonameid=i, countrycode='FR', name=n, latitude=i, longitude=i,
                            alternatenames=['A Shared Alias']) for i, n in enumerate(['Elm', 'Oak', 'Oak'])}

    venues = {('FRA', name) for name in ('oak', 'elm', 'asharedalias')}
    assert resolve(venues, Gazetteer()) == {('FRA', 'elm'): (0, 0)}


def test_pooled_estimate_blocks_and_contrasts():
    short = _run(_rows())
    rest = _run(_rows('F', gap=4))
    rest.loc[0, 'won'] = 0
    a = pd.concat([short, rest], ignore_index=True)
    b = a.copy()
    b['date'] += pd.Timedelta(days=14)
    frame = pd.concat([a, b], ignore_index=True)
    table, comparisons = travel.report(frame, {}, n_boot=80)
    pooled = table.set_index('group').loc['loss_short']
    assert pooled.n == 2 and pooled.blocks == 2 and pooled.delta == pytest.approx(0.4)
    assert comparisons.iloc[0].delta == pytest.approx(1.0)
    assert np.isnan(comparisons.iloc[1].delta)
    assert table.set_index('group').loc['loss_4_7', 'n'] == 2


def test_summary_file_only_contains_aggregates_and_cannot_be_replaced(tmp_path, monkeypatch):
    rows = _rows()
    rows[-1]['tourney_date'] = rows[-1]['match_date']
    archive = dict(match_date=rows[-1]['match_date'], location='New Place',
                   winner_name='Amber A.', loser_name='Blue B.')
    f = _run(rows, [archive])
    monkeypatch.setattr(travel, 'load', lambda tour: f.assign(tour=tour))
    monkeypatch.setattr(travel, 'coordinates', lambda venues: {})
    path = tmp_path / 'aggregates.csv'
    travel.main(['--csv', str(path)])
    data = pd.read_csv(path)
    assert not {'date', 'origin', 'destination', 'player_a', 'player_b'} & set(data.columns)
    first = data[data.group.eq('loss_short') & data.comparison.isna()]
    assert first.n.tolist() == [1, 0, 1, 0]
    with pytest.raises(SystemExit):
        travel.main(['--csv', str(path)])
