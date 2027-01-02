"""Prüfung der Valuebetennis-Dateien (#188), nur erfundene Zeilen."""
import csv
import hashlib

import pandas as pd
import pytest

from src.evaluation import vbt_audit as vbt


def _row(mid, day, a, b, winner=1, round_=4, cat="Main tour", event="Testville Open - Testville", event_id=7, genre="atp",
         opening=(1.9, 1.9), closing=(1.8, 2.0), score="6-4 6-3"):
    return dict(zip(vbt.COLUMNS, [mid, day, event, event_id, cat, genre, "dur", round_, a, 10 * mid, b, 10 * mid + 1,
                                  *opening, *closing, 10 * mid + (winner - 1), score, ""]))


def _write(folder, rows, year=2023):
    folder.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=vbt.COLUMNS).to_csv(folder / f"{year}.csv", sep=";", index=False, encoding="utf-8-sig")


@pytest.fixture
def data(tmp_path):
    rows = [_row(1, "2023-03-06 10:00:00", "Anton Alpha", "Bruno Beta"),
            _row(2, "2023-03-07 00:00:00", "Carl Gamma", "Dario Delta", winner=2, round_=5),
            _row(3, "2023-03-08 12:00:00", "Emil Epsilon", "Fritz Zeta", round_=12, closing=(None, None)),
            _row(4, "2023-03-08 12:00:00", "Anna Eta", "Berta Theta", cat="Challenger", event="W25 Testdorf", event_id=8,
                 genre="wta", opening=(None, None), closing=(None, None))]
    _write(tmp_path / "s", rows)
    return vbt.load_vbt(tmp_path / "s", years=[2023])


def test_links_ohne_holdout():
    page = "".join(f'<a href="/datasets/valuebetennis-matchs-{y}.csv?v={"ab" * 32}">' for y in (2026, 2027))
    assert vbt.file_links(page) == {2026: ("/datasets/valuebetennis-matchs-2026.csv", "ab" * 32)}


def test_inhalt_wird_geprueft():
    good = ("\ufeff" + ";".join(vbt.COLUMNS) + "\n").encode()
    vbt.check_content(good, hashlib.sha256(good).hexdigest())
    with pytest.raises(ValueError, match="SHA-256"):
        vbt.check_content(good + b"x", hashlib.sha256(good).hexdigest())
    html = b"<html></html>"
    with pytest.raises(ValueError, match="Kopf"):
        vbt.check_content(html, hashlib.sha256(html).hexdigest())


def test_level_quoten_und_abdeckung(data):
    assert data.level.tolist() == ["main", "main", "main", "itf"]
    # Spieler 2 gewinnt: Quoten werden in die Sieger-Sicht gedreht
    assert data.loc[1, ["cloture_w", "cloture_l"]].tolist() == [2.0, 1.8]
    table = vbt.coverage(data).set_index(["genre", "level"])
    main = table.loc[("atp", "main")]
    assert (main.rows, main.timed, main.ouverture, main.cloture, main.first_wins) == (3, 66.7, 100, 66.7, 66.7)
    assert table.loc[("wta", "itf"), "beide"] == 0


def test_runden():
    df = pd.DataFrame(dict(tournoi_id=[1] * 6, tour=[1, 4, 5, 9, 10, 12]))
    assert vbt.round_names(df).tolist() == ["Q1", "R32", "R16", "QF", "SF", "F"]


def _local(path, rows):
    base = dict.fromkeys(vbt.LOCAL, "")
    base.update(tour="atp", level="main", tourney_id="1", tourney_name="Testville", tourney_date="20230306",
                source="sackmann", score="6-4 6-3", status="completed")
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, vbt.LOCAL)
        writer.writeheader()
        writer.writerows([{**base, **r} for r in rows])


def test_zuordnung_und_preise(tmp_path, data):
    _local(tmp_path / "m.csv", [
        dict(winner_name="Anton Alpha", loser_name="Bruno Beta", PSW="1.8", PSL="2.0", match_date="20230307"),
        dict(winner_name="Carl Gamma", loser_name="Dario Delta", score="7-5 7-5"),  # anderer Sieger
        dict(winner_name="Nie Gespielt", loser_name="Auch Nicht"),
        dict(winner_name="Anton Alpha", loser_name="Bruno Beta", tour="wta"),
        dict(winner_name="Anton Alpha", loser_name="Bruno Beta", tourney_date="20270104")])
    frame = vbt.link(tmp_path / "m.csv", data, "atp")
    assert frame.pos.tolist() == [0, 1, -1]
    table = vbt.assignment_table(frame).iloc[0]
    assert (table.matches, table.found, table.other_winner, table.double) == (3, 66.7, 50.0, 0)
    prices = vbt.price_table(frame).set_index("price")
    assert prices.loc["cloture", ["n", "median", "identical"]].tolist() == [1, 0, 100]
    assert prices.loc["ouverture", "median"] > 2
    assert vbt.leak_table(frame).set_index("price").loc["cloture", "diff"] == 0
    assert vbt.day_table(frame).iloc[0][["same_day", "day_before", "n"]].tolist() == [0, 100, 1]


def test_leck_wird_sichtbar(tmp_path):
    # Schlusskurs aus dem laufenden Match: der spätere Sieger steht fast fest
    _write(tmp_path / "s", [_row(1, "2023-03-06 10:00:00", "Anton Alpha", "Bruno Beta", closing=(1.01, 30.0))])
    df = vbt.load_vbt(tmp_path / "s", years=[2023])
    _local(tmp_path / "m.csv", [dict(winner_name="Anton Alpha", loser_name="Bruno Beta", PSW="1.9", PSL="1.9")])
    frame = vbt.link(tmp_path / "m.csv", df, "atp")
    assert vbt.leak_table(frame).set_index("price").loc["cloture", "diff"] < -0.5
    assert vbt.move_table(df).iloc[0].big_up == 100
    assert vbt.outliers(frame).iloc[0].gap > 40


def test_fehlende_tage():
    days = pd.date_range("2023-03-01", "2023-03-31")
    df = pd.DataFrame(dict(start=[d for d in days if d.day != 9 for _ in range(30)]))
    assert vbt.missing_days(df).values.tolist() == [[2023, 3, 1]]


def test_stabilitaet(tmp_path):
    old = [_row(1, "2023-03-06 10:00:00", "A Alpha", "B Beta"), _row(2, "2023-03-06 10:00:00", "C Gamma", "D Delta"),
           _row(3, "2023-03-30 10:00:00", "E Epsilon", "F Zeta")]
    new = [dict(old[0], score="6-4 6-4"), dict(old[2], score="6-0 6-0"), _row(4, "2023-03-05 10:00:00", "G Eta", "H Theta")]
    _write(tmp_path / "old", old)
    _write(tmp_path / "new", new)
    a, b = (vbt.load_vbt(tmp_path / n, years=[2023]) for n in ("old", "new"))
    assert vbt.stability(a, b, "2023-04-01") == dict(rows=2, changed=1, gone=1, added=1, score=1)
