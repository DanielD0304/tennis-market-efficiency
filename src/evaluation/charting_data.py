"""Zeitlich eingefrorene Schlagprofile (#149), nur für die nichtkommerzielle Studie #151.

Tennis Abstract Match Charting Project, Jeff Sackmann und Chartisten, CC BY-NC-SA 4.0.
https://github.com/JeffSackmann/tennis_MatchChartingProject
"""
import csv
import re
from functools import lru_cache
from pathlib import Path

import pandas as pd

from ..names import _ascii

ROOT = Path("data/mcp149")
# Letzter Git-Stand mit einem vollen UTC-Tag Abstand vor jedem Quartal 2019–2024.
REVISIONS = """2018-11-26 4ae95cee9897b767d6e0b598b0e3345224db3fe0
2019-02-06 ad0df9f601451e898eead3af9b01ca329c6e7be1
2019-03-31 6b40424d537ae4c5d500261be78de23d2f4e0f2b
2019-12-02 6d972b35b863c1cc55f9034916219cfbb801d384
2020-03-18 34bad79b7011e2502a2fa275c441ccc92f04f32b
2020-12-24 0ec18a2d098966f9dbdaf340f754244994e97815
2021-03-23 4b5c343cd761675041ca2fad7ec8cbc27a22838b
2021-06-15 e00ed7e45b3c5e73a6083b19b4ff307b10d9152b
2021-09-16 a88ca33d5a2fd87d8a9dd31cfbaea235a2fdbad7
2021-12-16 5ecb4f51f4a3b2b84c8848254d194fb5429a7b00
2022-03-15 a216edcdb3f984678c1defbb88f83a07f394fe19
2022-06-15 ebe36916a5ef9acba51d495f224d5b4d2aa825e1
2022-07-16 e058f9955cac2b8fc67b53329ee887b12469b159
2022-12-04 433143ec2aabfffa30baf4d81f2ae20759b8f63a
2023-03-10 2e7b35a4ad655a05c55d0abdfff0c448931b65f3
2023-09-11 e5bf7a2bde0446798374584442ceeeae1e49a725"""
KEY = ["match_id", "player"]
DIRECTIONS = ["crosscourt", "down_middle", "down_the_line", "inside_out", "inside_in"]
STROKES = ["shots", "winners", "induced_forced", "unforced"]
BUFFER = pd.Timedelta(days=21)


def revision(q):
    cutoff = (q - pd.Timedelta(days=1)).date().isoformat()
    return max(line for line in REVISIONS.splitlines() if line[:10] < cutoff).split()


def download():
    """Einmaliger, expliziter Download. Vorhandene Dateien bleiben unverändert."""
    import requests

    for line in REVISIONS.splitlines():
        folder = ROOT / line.split()[1]
        folder.mkdir(parents=True, exist_ok=True)
        for gender in "mw":
            for table in ("matches", "stats-ShotTypes", "stats-ReturnDepth", "stats-ShotDirection"):
                path = folder / f"charting-{gender}-{table}.csv"
                if not path.exists():
                    url = "https://raw.githubusercontent.com/JeffSackmann/tennis_MatchChartingProject"
                    response = requests.get(f"{url}/{folder.name}/{path.name}", timeout=60)
                    response.raise_for_status()
                    if not response.content.startswith(b"match_id"):
                        raise ValueError(path)
                    with path.open("xb") as file:
                        file.write(response.content)


@lru_cache(maxsize=20000)
def name(value):
    return re.sub("[^a-z]", "", _ascii(value))


def pair(a, b):
    return "|".join(sorted((a, b)))


def _rows(frame, kind, cols):
    sub = frame.loc[frame.row == kind, KEY + cols].drop_duplicates(KEY, keep=False)
    sub = sub.set_index(KEY).apply(pd.to_numeric, errors="coerce")
    return sub[sub.ge(0).all(axis=1)]


def counts(shots, depth, direction):
    parts = []
    for side in ("F", "B"):
        s = _rows(shots, side + "gs", STROKES)
        valid = (s.shots > 0) & (s.winners + s.induced_forced + s.unforced <= s.shots)
        parts.append(pd.DataFrame({side: s.shots, side + "_net": s.winners + s.induced_forced - s.unforced})[valid])
    d = _rows(depth, "Total", ["deep", "shallow"])
    d["located"] = d.deep + d.shallow  # very_deep ist keine zusätzliche Kategorie
    r = _rows(direction, "Total", DIRECTIONS)
    r["directed"] = r.sum(axis=1)
    parts.extend([d.loc[d.located > 0, ["deep", "located"]], r.loc[r.directed > 0, ["down_the_line", "directed"]]])
    return pd.concat(parts, axis=1, join="inner").reset_index()


@lru_cache(maxsize=1)
def snapshot(tour, day, sha):
    gender = {"atp": "m", "wta": "w"}[tour]

    def read(table, cols):
        # Alte Versionen enthalten offene Anführungszeichen im Feld Court und leere Zusatzspalten.
        path = ROOT / sha / f"charting-{gender}-{table}.csv"
        return pd.read_csv(path, encoding="latin1", quoting=csv.QUOTE_NONE, index_col=False,
                           low_memory=False, usecols=cols)

    m = read("matches", ["match_id", "Date", "Round", "Player 1", "Player 2"])
    m = m.dropna().drop_duplicates("match_id", keep=False)
    m["played"] = pd.to_datetime(m.Date.astype(str).str[:8], format="%Y%m%d", errors="coerce")
    m = m[m.played.le(day)].copy()
    for i in (1, 2):
        m[i] = m[f"Player {i}"].map(name)
    m["pair"] = [pair(a, b) for a, b in zip(m[1], m[2])]
    m = m.rename(columns={"Round": "round"})
    stat = counts(read("stats-ShotTypes", KEY + ["row"] + STROKES),
                  read("stats-ReturnDepth", KEY + ["row", "shallow", "deep"]),
                  read("stats-ShotDirection", KEY + ["row"] + DIRECTIONS))
    return m, stat


def profiles(m, stat, past, q):
    """past enthält nur abgeschlossene frühere Zeiträume. Keine Zuordnung über den Sieger."""
    start = q - pd.DateOffset(years=3)
    assert past.date.lt(q - BUFFER).all() and past.date.ge(start).all()
    m = m[m.played.ge(start) & m.played.lt(q - BUFFER)]
    ref = past[["pair", "round", "date", "match_id"]].rename(columns={"match_id": "local_id"})
    joined = m.merge(ref, on=["pair", "round"])
    joined = joined[(joined.played - joined.date).abs().le(pd.Timedelta(days=14))]
    joined = joined[~joined.match_id.duplicated(False) & ~joined.local_id.duplicated(False)]
    linked = joined[["match_id", 1, 2]].melt("match_id", var_name="player", value_name="who")
    linked["player"] = linked.player.astype(int)
    valid = linked.merge(stat, on=KEY, validate="1:1")
    group = valid.drop(columns="player").groupby("who")
    p = group.sum(numeric_only=True)
    p["n"] = group.size()
    p["fh"] = p.F_net / p.F
    p["bh"] = p.B_net / p.B
    p["share"] = p.F / (p.F + p.B)
    p["depth"] = p.deep / p.located
    p["line"] = p.down_the_line / p.directed
    return p.loc[p.n >= 5, ["n", "fh", "bh", "share", "depth", "line"]]
