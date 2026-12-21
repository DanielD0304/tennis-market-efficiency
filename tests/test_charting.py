"""Synthetische Daten für #149/#151."""
import numpy as np
import pandas as pd
import pytest

from src.evaluation import charting as c
from src.evaluation import charting_data as cd


def test_vintage():
    assert cd.revision(pd.Timestamp("2019-04-01"))[0] == "2019-02-06"
    assert cd.revision(pd.Timestamp("2024-10-01"))[0] == "2023-09-11"
    for q in pd.date_range("2019-01-01", "2024-10-01", freq="QS"):
        day, sha = cd.revision(q)
        assert len(sha) == 40 and pd.Timestamp(day) < q - pd.Timedelta(days=1)


def test_counts():
    cols = cd.KEY + ["row"]
    s = pd.DataFrame([["x", 1, "Fgs", 24, 4, 3, 5], ["x", 1, "Bgs", 33, 2, 1, 6]], columns=cols + cd.STROKES)
    d = pd.DataFrame([["x", 1, "Total", 8, 2]], columns=cols + ["deep", "shallow"])
    r = pd.DataFrame([["x", 1, "Total", 10, 5, 3, 1, 1]], columns=cols + cd.DIRECTIONS)
    a = cd.counts(s, d, r).iloc[0]
    assert (a.F_net, a.B_net, a.located, a.directed) == (2, -3, 10, 20)
    assert cd.counts(s, d.assign(deep=np.nan), r).empty
    assert cd.counts(s, d.assign(deep=0, shallow=0), r).empty
    assert cd.counts(s, d, pd.concat([r, r])).empty


def fixture():
    m, stat, history = [], [], []
    for i in range(6):
        date = pd.Timestamp("2020-03-01") + pd.Timedelta(days=30 * i)
        m.append([str(i), date, "F", "anna|bea", "anna", "bea"])
        for player in (1, 2):
            stat.append([str(i), player, 20, player, 10, -1, 10, 24, 4, 15])
        history.append([str(i), date, "F", "anna|bea", "anna", "bea", 1])
    history.append(["z", c.START, "F", "anna|bea", "bea", "anna", 0])
    h = pd.DataFrame(history, columns=["match_id", "date", "round", "pair", "a", "b", "label"])
    for side in "wl":
        h[side + "_svpt"], h[side + "_1stWon"], h[side + "_2ndWon"] = 60, 25, 12
    h = h.assign(surface="Clay", market_source="ps", rank_a=22, rank_b=41)
    return (h, pd.DataFrame(m, columns=["match_id", "played", "round", "pair", 1, 2]),
            pd.DataFrame(stat, columns=cd.KEY + ["F", "F_net", "B", "B_net", "deep", "located",
                                                 "down_the_line", "directed"]))


def test_history_only_and_symmetry():
    h, m, s = fixture()
    def x():
        return c.features(h, c.START, (m, s)).iloc[0]
    base = x()
    assert base.covered and base.fh == pytest.approx(.05)
    h.loc[6, ["label", "w_svpt", "l_svpt"]] = [1, 200, 300]
    s.loc[len(s)] = ["z", 1, 999, 333, 1, 0, 5, 5, 3, 3]
    assert x()[c.BASE + c.EXTRA].equals(base[c.BASE + c.EXTRA])
    h.loc[6, ["a", "b", "rank_a", "rank_b"]] = ["anna", "bea", 41, 22]
    np.testing.assert_allclose(x()[c.BASE + c.EXTRA].astype(float), -base[c.BASE + c.EXTRA].astype(float), atol=1e-12)
    m.loc[0, "round"] = "SF"
    assert x().covered
    m.loc[1, "played"] = c.START
    assert not x().covered


def test_ambiguous_match_and_buffer():
    h, m, s = fixture()
    h.loc[0, "date"] = h.loc[1, "date"]
    h.loc[2, "date"] = c.START - pd.Timedelta(days=21)
    assert not c.features(h, c.START, (m, s)).covered.any()
    with pytest.raises(AssertionError):
        cd.profiles(m, s, h, c.START)


def test_walk_no_future_fit_or_extrapolation():
    frame = pd.DataFrame({"date": pd.to_datetime(["2020-03-01", "2020-12-31", "2021-01-05", "2021-01-10"]),
                          "covered": [True, True, True, False], "label": [1, 0, 0, 1],
                          "p_market_fair": [.6, .3, .7, .4]})
    frame["q"] = frame.date.dt.to_period("Q").dt.start_time
    frame[c.BASE + c.EXTRA] = 1.
    initial = c.walk(frame)
    assert initial.loc[3, "plus"] == initial.loc[3, "control"] == .4
    frame.loc[1:, "label"] = 1
    frame.loc[1, c.EXTRA] = 900
    for model in ["simple", "shots", "control", "plus"]:
        assert c.walk(frame).loc[2, model] == initial.loc[2, model]
    with pytest.raises(AssertionError):
        c.predict(frame.iloc[:2], frame.iloc[2:3], True, True)
