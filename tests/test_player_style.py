"""Erfundene Matches für die optionalen Gruppen aus #127."""
import math
import pickle

import pandas as pd
import pytest

from src.feature_groups import group_columns
from src.features import FeatureBuilder
from src.models.gbdt import swap
from src.player_style import MIN_MATCHES, service


GROUPS = ('style', 'response', 'condition', 'recovery')
STANDARD = (100, 60, 42, 18, 8, 4)
BIG = (100, 55, 45, 20, 22, 6)
SURPRISE = (100, 60, 30, 12, 4, 8)


def match(day, a='A', b='B', won=True, left=STANDARD, right=STANDARD, **extra):
    row = dict(tour='atp', date=pd.Timestamp('2020-01-01') + pd.Timedelta(days=day),
               player_a=a, player_b=b, label=int(won), elo2_prob_a=0.6 if won else 0.4,
               score='6-3 6-4', status='completed', surface='Hard', round='R32')
    for side, stats in zip(('w', 'l'), (left, right) if won else (right, left)):
        if stats is not None:
            row.update({f'{side}_{k}': v for k, v in zip(('svpt', '1stIn', '1stWon', '2ndWon', 'ace', 'df'), stats)})
    return {**row, **extra}


def prepared():
    builder = FeatureBuilder(GROUPS)
    for d in range(MIN_MATCHES):
        builder.update(match(d, 'A', 'B'))
        builder.update(match(d, 'C', 'X', left=BIG))
        builder.update(match(d, 'D', 'Y'))
    return builder


def test_style_direction_condition_and_missing_last_match():
    b = prepared()
    before = b.row(match(10))
    assert before['style_aces_a'] == pytest.approx(.08)
    assert before['style_df_a'] == pytest.approx(.10)
    assert before['style_serve_gap_a'] == pytest.approx(.25)
    assert before['style_return_gap_a'] == pytest.approx(.25)
    assert before['style_balance_a'] == pytest.approx(.20)
    assert before['style_sd_a'] == pytest.approx(0)
    b.update(match(10, won=False, left=SURPRISE))
    row = b.row(match(11))
    assert row['last_serve_change_a'] == pytest.approx(-.18)
    assert row['last_return_change_b'] == pytest.approx(.18)
    assert row['last_serve_vs_return_a'] == pytest.approx(-.18)
    assert row['last_return_vs_serve_b'] == pytest.approx(.18)
    assert row['last_df_change_a'] == pytest.approx(.10)
    assert row['style_sd_a'] > 0
    b.update(match(11, right=None))
    row = b.row(match(12))
    assert math.isnan(row['last_serve_change_a'])
    assert math.isnan(row['last_return_change_b'])
    assert row['style_days_b'] == 2 and row['style_n_a'] == MIN_MATCHES + 1
    assert b.row(match(12, tour='wta'))['style_n_a'] == 0


def test_response_freezes_opponent_and_excludes_direct_matches():
    b = prepared()
    b.update(match(10, 'A', 'B', won=False, right=BIG))
    # B war vor dem Spiel genau wie D. Das Match selbst darf das Profil nicht verändern.
    r = b.row(match(11, 'A', 'D'))
    assert r['similar_weight_a'] == pytest.approx(0.5 ** (1 / 365))
    assert r['similar_res_a'] < 0
    assert r['similar_contrast_a'] == pytest.approx(0)
    assert b.row(match(11, 'A', 'C'))['similar_weight_a'] < r['similar_weight_a']
    assert b.row(match(11, 'A', 'B'))['similar_weight_a'] == 0
    assert math.isnan(b.row(match(11, 'A', 'new'))['similar_res_a'])
    b.update(match(11, 'B', 'X', left=BIG))
    r2 = b.row(match(11, 'A', 'D'))
    assert r['similar_weight_a'] == r2['similar_weight_a']
    b.update(match(12, 'A', 'C'))
    assert b.row(match(13, 'A', 'D'))['similar_contrast_a'] < 0


def test_walkover_and_retirement():
    b = prepared()
    b.update(match(20, status='W/O', score='W/O', round='F'))
    row = b.row(match(21, 'A', 'C'))
    assert row['load_points_a'] == row['final_7d_a'] == 0
    assert row['similar_weight_a'] == 0
    b.update(match(21, status='RET', score='6-3 1-0 RET'))
    row = b.row(match(22, 'A', 'C'))
    assert row['load_points_a'] == 200
    assert row['style_n_a'] == MIN_MATCHES and row['similar_weight_a'] == 0
    assert math.isnan(row['last_serve_change_a'])


def test_load_coverage_decay_title_and_sensitivity():
    b = FeatureBuilder(GROUPS)
    b.update(match(1, round='F', won=False))
    row = b.row(match(4))
    assert row['load_points_a'] == 200
    assert row['load_contested_b'] == pytest.approx(88)
    assert row['final_7d_a'] == row['title_7d_b'] == 1
    assert row['title_7d_a'] == 0
    assert b.row(match(8))['title_7d_b'] == 1
    assert b.row(match(9))['final_7d_a'] == 0
    b.update(match(10))
    b.update(match(11))
    assert math.isnan(b.row(match(12))['load_sensitivity_a'])
    b.update(match(12, won=False))
    row = b.row(match(13))
    assert row['load_sensitivity_a'] < 0 < row['load_sensitivity_b']
    assert row['load_short_rest_a'] == 1
    b.update(match(13, left=None))
    row = b.row(match(14))
    assert math.isnan(row['load_points_b']) and math.isnan(row['load_effect_a'])
    assert row['load_coverage_a'] == .75
    assert b.row(match(22))['load_points_a'] == 0


def test_all_groups_no_current_match_data_and_symmetry():
    b = prepared()
    b.update(match(12, 'A', 'C', left=BIG, round='F'))
    cols = group_columns(GROUPS)

    def frame(builder, **kw):
        return pd.DataFrame([builder.row(match(13, **kw))])[cols]

    old = frame(b)
    pd.testing.assert_frame_equal(old, frame(b, won=False, right=None, left=SURPRISE,
                                             status='RET', round='F', elo2_prob_a=.99, minutes=450))
    pd.testing.assert_frame_equal(swap(old), frame(b, a='B', b='A'))
    pd.testing.assert_frame_equal(old, frame(pickle.loads(pickle.dumps(b))))


@pytest.mark.parametrize('bad', [dict(w_svpt=0), dict(w_df=None), dict(w_ace=float('inf')),
                                  dict(w_1stWon=70), dict(w_2ndWon=39), dict(w_df=-1)])
def test_invalid_stat_lines_skipped(bad):
    assert service(match(1, **bad), 'w') is None
