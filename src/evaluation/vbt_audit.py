"""
Prüfung der freien Valuebetennis-Dateien (#188): Abdeckung, Zuordnung, Preise, Leck, Uhrzeiten, Stabilität.
Nur aggregierte Tabellen, keine Rohdaten und kein Modell. Ergebnis und Schwellen stehen in docs/DATENQUELLEN.md.

    python -m src.evaluation.vbt_audit --download     # einmal laden, je Ladetag ein Ordner unter data/raw/vbt/
    python -m src.evaluation.vbt_audit                # Tabellen aus dem neuesten Stand
"""
import argparse
import csv
import hashlib
import json
import re
from collections import Counter
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from ..sources.build import MatchIndex
from ..sources.common import MATCHES_PATH, RAW_DIR, TOURS, http_get, status_from_score
from .metrics import paired_bootstrap, pointwise_log_loss
from .predictors import power_fair
from .recovery_clock import espn_times

PAGE_URL = "https://www.valuebetennis.com/en/donnees.htm"
BASE_URL = "https://www.valuebetennis.com"
YEARS = range(2021, 2027)  # 2027 ist Holdout und wird nie geladen
VBT_DIR = Path(RAW_DIR) / "vbt"
COLUMNS = ("match_id;date;tournoi;tournoi_id;categorie;genre;surface;tour;joueur1;joueur1_id;joueur2;joueur2_id;"
           "cote1_ouverture;cote2_ouverture;cote1_cloture;cote2_cloture;vainqueur_id;score;duree_min").split(";")
MAX_BYTES = 60_000_000


def file_links(page):
    """Jahr -> (Pfad, vom Anbieter genannter SHA-256) für die erlaubten Jahre."""
    found = re.findall(r'href="(/datasets/valuebetennis-matchs-(\d{4})\.csv)\?v=([0-9a-f]{64})"', page)
    return {int(year): (path, digest) for path, year, digest in found if int(year) in YEARS}


def check_content(raw, digest):
    """Nur reinen CSV-Text mit dem erwarteten Kopf und der genannten Prüfsumme annehmen."""
    if len(raw) > MAX_BYTES:
        raise ValueError(f"Datei größer als erwartet: {len(raw)} Bytes")
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("SHA-256 weicht von der Angabe des Anbieters ab")
    header = raw.decode("utf-8-sig").split("\n", 1)[0].strip().split(";")
    if header != COLUMNS or b"\x00" in raw:
        raise ValueError(f"Unerwarteter Inhalt, Kopf: {header[:5]}")


def download(folder=VBT_DIR, today=None):
    """Die Jahresdateien in einen Ordner je Ladetag. Vorhandene Dateien bleiben unangetastet."""
    target = Path(folder) / (today or date.today()).isoformat()
    target.mkdir(parents=True, exist_ok=True)
    links = file_links(http_get(PAGE_URL).text)
    missing = set(YEARS) - set(links)
    if missing:
        raise ValueError(f"Keine Links für {sorted(missing)}")
    manifest = {}
    for year, (path, digest) in sorted(links.items()):
        file = target / f"{year}.csv"
        if not file.exists():
            response = http_get(f"{BASE_URL}{path}?v={digest}", timeout=180)
            check_content(response.content, digest)
            file.write_bytes(response.content)
        manifest[year] = dict(sha256=hashlib.sha256(file.read_bytes()).hexdigest(), bytes=file.stat().st_size)
        print(year, manifest[year], flush=True)
    info = dict(page=PAGE_URL, loaded=datetime.now(timezone.utc).isoformat(timespec="seconds"), files=manifest)
    (target / "manifest.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    return target


def levels(df):
    """Level wie im Projekt. Der Anbieter führt W25 bis W100 als 'Challenger', bei uns ist das ITF."""
    itf = (df.categorie == "ITF") | df.tournoi.str.match(r"[WM]\d")
    level = np.where(itf, "itf", np.where(df.categorie == "Challenger", "challenger", "main"))
    return np.where(df.categorie.str.startswith("Coupe Davis"), "team", level)


def load_vbt(folder, years=YEARS):
    frames = [pd.read_csv(Path(folder) / f"{y}.csv", sep=";", encoding="utf-8-sig", low_memory=False).assign(year=y)
              for y in years]
    df = pd.concat(frames, ignore_index=True)
    df["start"] = pd.to_datetime(df.date)
    df["level"] = levels(df)
    for kind in ("ouverture", "cloture"):
        pair = df[[f"cote1_{kind}", f"cote2_{kind}"]]
        df[kind] = (pair > 1).all(axis=1)
        # Quoten in Sieger/Verlierer-Sicht wie in data/matches.csv
        first = df.vainqueur_id == df.joueur1_id
        df[f"{kind}_w"] = pair.iloc[:, 0].where(first, pair.iloc[:, 1]).where(df[kind])
        df[f"{kind}_l"] = pair.iloc[:, 1].where(first, pair.iloc[:, 0]).where(df[kind])
    df["timed"] = df.start.dt.strftime("%H:%M:%S") != "00:00:00"
    return df


def coverage(df):
    """Je Tour, Level und Jahr: Zeilen und Anteile. first_wins: Anteil der Zeilen, in denen Spieler 1 gewinnt."""
    g = df.assign(beide=df.ouverture & df.cloture, score_da=df.score.notna(),
                  first_wins=df.vainqueur_id == df.joueur1_id).groupby(["genre", "level", "year"])
    cols = ["score_da", "timed", "ouverture", "cloture", "beide", "first_wins"]
    return g[cols].mean().mul(100).round(1).assign(rows=g.size()).reset_index()


ROUNDS = {12: "F", 10: "SF", 9: "QF", 8: "RR", 11: "BR"}


def round_names(df):
    """Rundencode des Anbieters (1-3 Qualifikation, 4-7 Runden vor dem Viertelfinale) -> 'Q1', 'R32' usw."""
    main = df.tour.between(4, 7)
    last = df.tour.where(main).groupby(df.tournoi_id).transform("max")
    early = (2.0 ** (last - df.tour + 4)).where(main)
    names = df.tour.map(ROUNDS)
    names = names.where(~main, "R" + early.fillna(0).astype(int).astype(str))
    return names.where(~df.tour.between(1, 3), "Q" + df.tour.astype(str)).fillna("")


def vbt_rows(df):
    """Zeilen im Schema von build.MatchIndex, Sieger zuerst. Turnierstart: erster Tag des Hauptfelds."""
    first = df.vainqueur_id == df.joueur1_id
    main = df.start.where(df.tour > 3).groupby(df.tournoi_id).transform("min").fillna(df.start)
    frame = pd.DataFrame(dict(
        source="vbt", winner_name=df.joueur1.where(first, df.joueur2), loser_name=df.joueur2.where(first, df.joueur1),
        match_date=df.start.dt.strftime("%Y%m%d"), tourney_date=main.dt.strftime("%Y%m%d"),
        tourney_id=df.tournoi_id.astype(str), tourney_name=df.tournoi, round=round_names(df),
        score=df.score.fillna(""), pos=df.index))
    return frame.to_dict("records")


LOCAL = ["tour", "level", "tourney_id", "tourney_name", "location", "tourney_date", "match_date", "round", "source",
         "winner_name", "loser_name", "score", "status", "PSW", "PSL"]


def load_local(path, tour, first=min(YEARS)):
    """Nur die nötigen Spalten ab 2021 als Text, so wie build.py sie liest."""
    with open(path, newline="", encoding="utf-8") as f:
        return [{c: r[c] for c in LOCAL} for r in csv.DictReader(f)
                if r["tour"] == tour and f"{first}0101" <= r["tourney_date"] < f"{max(YEARS) + 1}0101"]


def assign(local, vbt):
    """
    Für jedes lokale Match die passende Zeile des Anbieters: -> Tabelle mit pos (Zeile in vbt oder -1) und same (gleicher
    Sieger?). Erst Namen, dann Nachname plus gleiches Ergebnis (wie build.py).
    """
    index = MatchIndex()
    for row in vbt:
        index.add(row)
    out = []
    for row in local:
        hit, same = index.find(row)
        if hit is None:
            hit, same = index.find_by_score(row), True
        out.append((hit["pos"], same) if hit else (-1, None))
    return pd.DataFrame(out, columns=["pos", "same"])


def link(path, df, tour):
    """Lokale Matches einer Tour mit den Spalten des Anbieters (v_...)."""
    local = load_local(path, tour)
    pairs = assign(local, vbt_rows(df[df.genre == tour]))
    frame = pd.concat([pd.DataFrame(local), pairs], axis=1)
    frame["date"] = pd.to_datetime(frame.match_date.where(frame.match_date != "", frame.tourney_date).str[:8])
    frame["year"] = frame.tourney_date.str[:4].astype(int)
    got = df.reindex(frame.pos)[["match_id", "start", "timed", "score", "level"] +
                                [f"{k}_{s}" for k in ("ouverture", "cloture") for s in "wl"]]
    return frame.join(got.add_prefix("v_").reset_index(drop=True))


def assignment_table(frame, by=("tour", "level", "year")):
    """found und other_winner in Prozent, double: lokale Zeilen, die sich eine Zeile des Anbieters teilen."""
    f = frame.assign(found=frame.pos >= 0)
    f["double"] = f.found & f.duplicated(["tour", "pos"], keep=False)
    f["other"] = f.found & (f.same == False)  # noqa: E712  (None: nicht gefunden)
    f["scored"] = f.found & f.v_score.notna()
    g = f.groupby(list(by))
    n, found = g.size(), g.found.sum()
    return pd.DataFrame(dict(matches=n, found=(100 * found / n).round(1), other_winner=(100 * g.other.sum() / found).round(2),
                             double=g.double.sum(), scored=(100 * g.scored.sum() / n).round(1))).reset_index()


def priced(frame, kind, start="2022-03-01", end="2026-01-31"):
    """Gespielte Haupttour-Matches mit Pinnacle (tennis-data) und Preis des Anbieters, beide ohne Marge."""
    f = frame[(frame.level == "main") & (frame.same == True) & frame.status.eq("completed")  # noqa: E712
              & frame.v_start.between(start, pd.Timestamp(end) + timedelta(days=1))].copy()
    ps = f[["PSW", "PSL"]].apply(pd.to_numeric, errors="coerce")
    f = f[(ps > 1).all(axis=1) & f[f"v_{kind}_w"].notna()]
    f["p_ref"] = power_fair(ps.PSW[f.index], ps.PSL[f.index])
    f["p_vbt"] = power_fair(f[f"v_{kind}_w"], f[f"v_{kind}_l"])
    return f


def price_table(frame, end="2026-01-31"):
    rows = []
    for tour, t in frame.groupby("tour"):
        for kind in ("ouverture", "cloture"):
            f = priced(t, kind, end=end)
            gap = (f.p_vbt - f.p_ref).abs() * 100
            exact = (f[f"v_{kind}_w"].round(2) == f.PSW.astype(float)) & (f[f"v_{kind}_l"].round(2) == f.PSL.astype(float))
            rows.append(dict(tour=tour, price=kind, n=len(f), median=gap.median(), p95=gap.quantile(.95),
                             over3=100 * (gap > 3).mean(), identical=100 * exact.mean()))
    return pd.DataFrame(rows).round(2)


def leak_table(frame, end="2024-12-31"):
    """Log Loss gegen Pinnacle auf denselben Matches, Block-Bootstrap über Turnier und Woche. Negativ: Anbieter besser."""
    rows = []
    for tour, t in frame.groupby("tour"):
        for kind in ("ouverture", "cloture"):
            f = priced(t, kind, end=end)
            ones = np.ones(len(f))
            ours, ref = pointwise_log_loss(ones, f.p_vbt), pointwise_log_loss(ones, f.p_ref)
            b = paired_bootstrap(ours, ref, groups=f.tourney_id + "|" + f.date.dt.strftime("%G-%V"))
            rows.append(dict(tour=tour, price=kind, n=len(f), vbt=np.mean(ours), pinnacle=np.mean(ref),
                             diff=b["mean_diff"], ci_low=b["ci_low"], ci_high=b["ci_high"]))
    return pd.DataFrame(rows).round(4)


def outliers(frame, end="2024-12-31", n=20):
    f = priced(frame, "cloture", end=end)
    f["gap"] = 100 * (f.p_vbt - f.p_ref)
    f = f.loc[f.gap.abs().sort_values(ascending=False).index[:n]]
    return f[["tour", "v_start", "tourney_name", "round", "winner_name", "loser_name", "score", "PSW", "PSL",
              "v_ouverture_w", "v_ouverture_l", "v_cloture_w", "v_cloture_l", "gap"]].assign(gap=f.gap.round(1))


def move_table(df, start="2022-03-01", end="2024-12-31"):
    """
    Hinweis auf Preise aus dem laufenden Match, auch ohne Pinnacle: Bewegung Eröffnung zu Schluss aus Sicht des Siegers
    und Log Loss beider Preise. big_up und big_down: Bewegung über 15 Punkte zum Sieger hin und von ihm weg.
    """
    f = df[df.ouverture & df.cloture & df.start.between(start, pd.Timestamp(end) + timedelta(days=1))]
    f = f[f.score.map(status_from_score) == "completed"]
    o, c = power_fair(f.ouverture_w, f.ouverture_l), power_fair(f.cloture_w, f.cloture_l)
    ones = np.ones(len(f))
    f = f[["genre", "level"]].assign(n=1, move=100 * (c - o), big_up=100. * (c - o > .15), big_down=100. * (o - c > .15),
                                     sure=100. * (np.maximum(c, 1 - c) > .98), ll_open=pointwise_log_loss(ones, o),
                                     ll_close=pointwise_log_loss(ones, c))
    return f.groupby(["genre", "level"]).agg(dict(n="sum", move="mean", big_up="mean", big_down="mean", sure="mean",
                                                  ll_open="mean", ll_close="mean")).round(4).reset_index()


def missing_days(df, limit=20):
    """Tage zwischen Januar und November, an denen der Anbieter kaum Matches führt (sonst über 100 am Tag)."""
    per_day = df.groupby(df.start.dt.normalize()).size()
    days = pd.date_range(df.start.min().normalize(), df.start.max().normalize())
    per_day = per_day.reindex(days, fill_value=0)
    thin = per_day[(per_day < limit) & per_day.index.month.isin(range(1, 12))]
    return thin.groupby([thin.index.year, thin.index.month]).size().rename_axis(["year", "month"]).rename("days").reset_index()


def day_table(frame):
    """Anbietertag minus bekannter Spieltag in Prozent, nur Zeilen mit eigenem Matchdatum."""
    f = frame[(frame.pos >= 0) & (frame.match_date != "") & (frame.match_date != frame.tourney_date)]
    diff = (f.v_start.dt.normalize() - f.date).dt.days
    flags = pd.DataFrame(dict(tour=f.tour, level=f.level, same_day=diff == 0, day_before=diff == -1, earlier=diff < -1,
                              later=diff > 0))
    g = flags.groupby(["tour", "level"])
    return g.mean().mul(100).round(1).assign(n=g.size()).reset_index()


def espn_minutes(frame, tour):
    """Differenz Anbieter minus ESPN in Minuten für Haupttour-Matches mit beiden Zeiten (Archiv aus #137 bis 2024)."""
    f = frame[(frame.tour == tour) & (frame.level == "main") & (frame.same == True)  # noqa: E712
              & frame.v_timed.eq(True) & (frame.v_start < "2025-01-01")].copy()
    f["day"] = f.v_start.dt.normalize()
    f = f.sort_values("day").reset_index(drop=True)
    times = espn_times(f.rename(columns=dict(winner_name="player_a", loser_name="player_b"))
                       [["player_a", "player_b", "day"]].rename(columns=dict(day="date")), tour)
    return pd.DataFrame([dict(tour=tour, diff=(f.v_start[i] - c.start.replace(tzinfo=None)).total_seconds() / 60,
                              espn_minute=c.start.minute, vbt_minute=f.v_start[i].minute) for i, c in times.items()])


def time_table(diff):
    g = diff.groupby("tour")
    d = diff["diff"]
    return pd.DataFrame(dict(
        n=g.size(), median=g["diff"].median(), same=g["diff"].apply(lambda s: 100 * (s == 0).mean()),
        within15=(d.abs() <= 15).groupby(diff.tour).mean() * 100, within60=(d.abs() <= 60).groupby(diff.tour).mean() * 100,
        vbt_later=(d > 0).groupby(diff.tour).mean() * 100, vbt_half_hour=(diff.vbt_minute % 30 == 0).groupby(diff.tour).mean() * 100,
        espn_half_hour=(diff.espn_minute % 30 == 0).groupby(diff.tour).mean() * 100)).round(1).reset_index()


def stability(old, new, loaded, days=14):
    """Zeilen, die beim ersten Laden älter als 14 Tage waren: geändert, verschwunden, dazugekommen (je Spalte)."""
    limit = pd.Timestamp(loaded) - timedelta(days=days)
    a, b = (d.loc[d.start < limit, COLUMNS].set_index("match_id") for d in (old, new))
    both = a.index.intersection(b.index)
    x, y = a.loc[both], b.loc[both]
    changed = (x != y) & ~(x.isna() & y.isna())
    return dict(rows=len(a), changed=int(changed.any(axis=1).sum()), gone=len(a.index.difference(b.index)),
                added=len(b.index.difference(a.index)), **{c: int(n) for c, n in changed.sum().items() if n})


def snapshots(folder=VBT_DIR):
    return sorted(p.parent for p in Path(folder).glob("*/manifest.json"))


def show(title, table):
    """Markdown ohne Zusatzpaket."""
    print(f"\n### {title}\n")
    print("| " + " | ".join(map(str, table.columns)) + " |")
    print("|" + "---|" * len(table.columns))
    for row in table.itertuples(index=False):
        print("| " + " | ".join(map(str, row)) + " |", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--download", action="store_true", help="Jahresdateien laden und beenden")
    parser.add_argument("--matches", default=MATCHES_PATH)
    parser.add_argument("--tour", choices=TOURS, action="append")
    parser.add_argument("--outliers", action="store_true", help="größte Abweichungen als Einzelzeilen (nicht ins Repo)")
    parser.add_argument("--stability", action="store_true", help="ältesten und neuesten Stand vergleichen und beenden")
    args = parser.parse_args(argv)
    if args.download:
        return download()
    found = snapshots()
    if not found:
        raise SystemExit("Keine Daten, zuerst --download")
    if args.stability:
        if len(found) < 2:
            raise SystemExit("Zum Vergleich fehlt ein zweiter Ladetag")
        result = stability(load_vbt(found[0]), load_vbt(found[-1]), found[0].name)
        return show(f"Stabilität {found[0].name} gegen {found[-1].name}", pd.DataFrame([result]))
    df = load_vbt(found[-1])
    print(f"Stand {found[-1].name}, {len(df)} Zeilen, doppelte match_id: {df.match_id.duplicated().sum()}")
    tours = args.tour or TOURS
    df = df[df.genre.isin(tours)]
    show("Abdeckung in Prozent", coverage(df))
    show("Monate mit Tagen fast ohne Matches", missing_days(df))
    frame = pd.concat([link(args.matches, df, tour) for tour in tours], ignore_index=True)
    show("Zuordnung zu data/matches.csv", assignment_table(frame))
    june = frame[(frame.date >= "2026-06-01") & (frame.date <= df.start.max())]
    show("Seit Juni 2026", assignment_table(june, by=("tour", "level")))
    show("Preise gegen Pinnacle, Haupttour 03/2022 bis 01/2026 (Prozentpunkte)", price_table(frame))
    show("Log Loss gegen Pinnacle, Haupttour 03/2022 bis 12/2024", leak_table(frame))
    show("Bewegung Eröffnung bis Schluss, 03/2022 bis 12/2024", move_table(df))
    show("Spieltag gegen data/matches.csv", day_table(frame))
    show("Uhrzeit gegen ESPN, Haupttour 2021 bis 2024 (Minuten, Prozent)",
         time_table(pd.concat([espn_minutes(frame, tour) for tour in tours])))
    if args.outliers:
        show("Größte Abweichungen", outliers(frame))


if __name__ == "__main__":
    main()
