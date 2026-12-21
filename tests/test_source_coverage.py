"""Nur synthetische Quellen in der Abdeckungsdiagnose."""
import pandas as pd

from src.evaluation import source_coverage as coverage


def test_point_counts():
    points = pd.DataFrame(dict(match_id=["x", "x", "y", "z"], PointWinner=[1, 2, 0, 1],
                               PointServer=[2, 1, 2, 0], Speed_KMH=[0, 161, 133, 188],
                               P1DistanceRun=[1., 0, 2., 3.], P2DistanceRun=[5., 1., 1., 2.],
                               ReturnDepth=["D", "X", "ND", "ND"]))
    assert coverage.point_counts(points, "fake") == dict(
        event="fake", matches=1, points=2, speed=1, distance_both=1, return_depth=1,
        rally_positive=0, width=0, distance_matches=1, speed_matches=1)


def test_prior_rankings():
    games = pd.DataFrame(dict(tourney_date=[20240120, 20240101, 20240115, 20240109, 20240120],
                              winner_id=[1, 1, 1, 1, 3], loser_id=[2, 2, 2, 3, 2]), index=[4, 5, 6, 8, 9])
    past = pd.DataFrame(dict(ranking_date=[20240101, 20240101, 20240109, 20240119, 20240119],
                             player=[1, 2, 3, 2, 2], rank=[1, 2, 3, 2, 7], points=[100, 90, 80, 90, 20]))
    result = coverage.prior_rankings(games, past)
    assert result.tolist() == [False, False, True, False, False]
    assert result.index.equals(games.index)
    extra = past.assign(ranking_date=20240121)
    assert coverage.prior_rankings(games, pd.concat([past, extra])).equals(result)


def test_vorjahresliste_am_fensteranfang(monkeypatch, tmp_path, capsys):
    folder = tmp_path / "sackmann"
    folder.mkdir()
    monkeypatch.setattr(coverage, "FILES", {"atp": {"main": "atp_matches"}})
    monkeypatch.setattr(coverage, "YEARS", [2021])
    games = pd.DataFrame(dict(tourney_date=[20210104], winner_id=[1], loser_id=[2]))
    games.to_csv(folder / "atp_matches_2021.csv", index=False)
    ranks = pd.DataFrame(dict(ranking_date=[20201228, 20201228, 20210104], player=[1, 2, 1],
                              rank=[1, 2, 1], points=[100, 90, 110]))
    monkeypatch.setattr(coverage, "archive", lambda path: ranks)
    monkeypatch.setattr(coverage, "raw_coverage", lambda path: [])
    monkeypatch.setattr(coverage, "slam_coverage", lambda: [])
    monkeypatch.setattr("sys.argv", ["audit", "--raw", str(tmp_path), "--archive"])
    coverage.main()
    assert "Ranglisten 1 Spieler 1 Beide vor Turnierstart 1 / 1" in capsys.readouterr().out


def test_raw_coverage(tmp_path, monkeypatch):
    folder = tmp_path / "sackmann"
    folder.mkdir()
    monkeypatch.setattr(coverage, "FILES", {"atp": {"main": "fake"}})
    monkeypatch.setattr(coverage, "YEARS", [2024])
    row = dict(tourney_level="A", winner_id=1, loser_id=2, winner_rank_points=3, loser_rank_points=0,
               winner_seed=1, loser_seed=None, winner_entry=None, loser_entry=None, draw_size=32,
               winner_ht=None, loser_ht=170)
    pd.DataFrame([row]).to_csv(folder / "fake_2024.csv", index=False)
    assert list(coverage.raw_coverage(tmp_path)) == [dict(
        source="sackmann", tour="atp", level="main", matches=1, id_both=1, rank_points_both=0,
        ht_both=0, seed_any=1, entry_any=0, draw_size=1)]
