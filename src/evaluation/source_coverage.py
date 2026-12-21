"""Quellensichtung #154. Nur aggregierte Vollständigkeit, keine Prognosen oder Rohdatenausgabe."""
import argparse
import io
from pathlib import Path

import pandas as pd
import requests

from ..sources.sackmann import FILES, MIRROR_URL, level_of

YEARS = range(2021, 2025)


def raw_coverage(folder):
    for tour, files in FILES.items():
        parts = []
        for kind, prefix in files.items():
            for year in YEARS:
                df = pd.read_csv(folder / "sackmann" / f"{prefix}_{year}.csv", low_memory=False)
                df["level"] = df.tourney_level.map(lambda code: level_of(kind, code))
                parts.append(df)
        frame = pd.concat(parts, ignore_index=True)
        for level, f in frame.groupby("level"):
            row = dict(source="sackmann", tour=tour, level=level, matches=len(f))
            for col in ("id", "rank_points", "ht", "seed", "entry"):
                pair = f[["winner_" + col, "loser_" + col]]
                if col in ("entry", "seed"):
                    row[col + "_any"] = pair.notna().any(axis=1).sum()
                else:
                    row[col + "_both"] = pair.apply(pd.to_numeric, errors="coerce").gt(0).all(axis=1).sum()
            row["draw_size"] = pd.to_numeric(f.draw_size, errors="coerce").gt(0).sum()
            yield row


def archive(path):
    r = requests.get(f"{MIRROR_URL}/{path}", timeout=60)
    r.raise_for_status()
    return pd.read_csv(io.BytesIO(r.content), encoding="latin1", low_memory=False)


def point_counts(f, event):
    f = f.loc[f.PointWinner.isin([1, 2]) & f.PointServer.isin([1, 2])]

    def numeric(key):
        return pd.to_numeric(f.get(key, pd.Series(index=f.index, dtype=float)), errors="coerce")

    def tags(key):
        return f.get(key, pd.Series(index=f.index, dtype=str))

    speed = numeric("Speed_KMH").gt(0)
    distance = numeric("P1DistanceRun").gt(0) & numeric("P2DistanceRun").gt(0)
    depth = tags("ReturnDepth").isin(["D", "ND"])
    return dict(event=event, matches=f.match_id.nunique(), points=len(f),
                speed=speed.sum(), distance_both=distance.sum(), return_depth=depth.sum(),
                rally_positive=numeric("RallyCount").gt(0).sum(), width=tags("ServeWidth").notna().sum(),
                distance_matches=f[distance].match_id.nunique(), speed_matches=f[speed].match_id.nunique())


def slam_coverage():
    for year in YEARS:
        events = ["wimbledon", "usopen"]
        if year == 2021:
            events += ["ausopen", "frenchopen"]
        for event in events:
            f = archive(f"slam_pointbypoint/{year}-{event}-points.csv")
            yield point_counts(f, f"{year}-{event}")


def prior_rankings(games, ranks):
    """Einzel pro Tour, nur der letzte Eintrag strikt vor Turnierbeginn, höchstens 14 Tage alt."""
    dates = pd.to_numeric(ranks.ranking_date, errors="coerce")
    # Für Turniere Anfang Januar kann der letzte verfügbare Stand im Dezember liegen.
    r = ranks.loc[dates.between(20201201, 20241231)].dropna(subset=["player", "rank", "points"]).copy()
    r = r[(r["rank"] > 0) & (r.points > 0)]
    r["date"] = pd.to_datetime(r.ranking_date.astype(str), format="%Y%m%d")
    r["id"] = r.player.astype(int)
    r = r.drop_duplicates(["date", "id"], keep=False).sort_values("date")
    left = pd.DataFrame({"start": pd.to_datetime(games.tourney_date.astype(str), format="%Y%m%d")})
    both = pd.Series(True, index=games.index)
    for side in ("winner", "loser"):
        left["id"] = games[side + "_id"].fillna(-1).astype(int)
        m = pd.merge_asof(left.reset_index(drop=True).sort_values("start").assign(row=lambda x: x.index),
                          r, by="id", left_on="start", right_on="date", allow_exact_matches=False,
                          tolerance=pd.Timedelta(days=14))
        both &= m.sort_values("row").date.notna().to_numpy()
    return both


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--archive", action="store_true", help="Zusätzlich den festgelegten Mirror lesen")
    args = parser.parse_args()
    print(pd.DataFrame(raw_coverage(args.raw)).to_csv(index=False), flush=True)
    if args.archive:
        print(pd.DataFrame(slam_coverage()).to_csv(index=False), flush=True)
        for tour in FILES:
            ranks = archive(f"{tour}/{tour}_rankings_20s.csv")
            d = pd.to_numeric(ranks.ranking_date, errors="coerce")
            dev = ranks[d.between(20210101, 20241231)]
            games = pd.concat([pd.read_csv(args.raw / "sackmann" / f"{tour}_matches_{y}.csv",
                                           usecols=["tourney_date", "winner_id", "loser_id"])
                               for y in YEARS], ignore_index=True)
            print(tour, "Ranglisten", dev.ranking_date.nunique(), "Spieler", dev.player.nunique(),
                  "Beide vor Turnierstart", prior_rankings(games, ranks).sum(), "/", len(games))


if __name__ == "__main__":
    main()
