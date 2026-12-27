"""
Lädt alle Matchdaten (ATP und WTA) herunter und baut data/matches.csv.

    python -m src.update_data          # täglicher Refresh (nur Neues)
    python -m src.update_data --full   # alles neu laden (z.B. nach Löschen von data/)
    python -m src.update_data --levels main   # nur Haupttour (ohne Challenger/ITF)

Standard sind alle Level (Haupttour inkl. Qualifikation, Challenger, ITF): Elo, Historien und Features
laufen über alle Level einer Tour gemeinsam, weil Spieler zwischen den Leveln wechseln. Nach dem Ende des
Sackmann-Archivs kommen ATP-Haupttour, Challenger und WTA-Haupttour mit Stats von TennisMyLife
(sources/tml.py, nur nicht-kommerzielle Nutzung), ITF und WTA 125 aus den abgerechneten Polymarket-/Kalshi-Märkten
(data/odds/history, siehe sources/markets.py), sofern die Historie geladen ist.

Ohne pandas lauffähig. Der MatchPredictor ruft update() automatisch auf,
wenn der letzte Refresh älter als 24 Stunden ist.
"""
import argparse
import json
import os
import time
from datetime import date, datetime, timedelta

from .sources import build as build_mod
from .sources import espn, markets, sackmann, tml, tuk
from .sources.common import DATA_DIR, LEVELS, MATCHES_PATH, TOURS, write_matches
from .sources.market_names import TourIndex, known_day

# Erstes Jahr von data/matches.csv. Eine längere Historie (--first-year vor FIRST_YEAR, #53) geht in eigene Dateien
# (history_paths): build() kanonisiert Namen über alle geladenen Zeilen (NameRegistry, Alias-Gruppen, Stimmen für
# Kurzformen), mehr Jahre würden also auch die Zeilen ab FIRST_YEAR verändern, die Training, Live-Pfad und BASELINE.md
# lesen.
FIRST_YEAR = 2015
STATE_PATH = os.path.join(DATA_DIR, "update_state.json")
# So viele Tage vor dem Ende der Sackmann-Daten fängt ESPN an (Überlappung für laufende Turniere)
ESPN_OVERLAP_DAYS = 14
# Die letzten Tage bei ESPN neu laden, weil sich Matches dort noch ändern
ESPN_REFRESH_DAYS = 3
# TennisMyLife-Dateien frühestens nach so vielen Stunden neu laden (die Seite pflegt das laufende Jahr täglich)
TML_MAX_AGE_HOURS = 20


def last_update():
    try:
        with open(STATE_PATH, encoding="utf-8") as f:
            return datetime.fromisoformat(json.load(f)['updated'])
    except (OSError, ValueError, KeyError):
        return None


def is_stale(max_age_hours=24):
    last = last_update()
    return last is None or not os.path.exists(MATCHES_PATH) or datetime.now() - last > timedelta(hours=max_age_hours)


def history_paths(first_year):
    """
    (Matches-Datei, Zustandsdatei) für einen Lauf ab first_year. Ab FIRST_YEAR die gemeinsame data/matches.csv, davor
    eigene Dateien (data/matches_from2005.csv, data/update_state_from2005.json, #53), damit die lange Historie die
    Kanonisierung der gemeinsamen Datei nicht ändert. history.load_long setzt beide wieder zusammen.
    """
    if first_year >= FIRST_YEAR:
        return MATCHES_PATH, STATE_PATH
    return (os.path.join(DATA_DIR, f"matches_from{first_year}.csv"),
            os.path.join(DATA_DIR, f"update_state_from{first_year}.json"))


def _coverage(rows):
    """Anzahl Matches je 'tour/level/source' (Daten-Abdeckung pro Level)."""
    from collections import Counter
    return dict(sorted(Counter(f"{r.get('tour')}/{r.get('level') or 'main'}/{r.get('source')}" for r in rows).items()))


def update(full=False, first_year=FIRST_YEAR, log=print, tours=TOURS, levels=LEVELS):
    """first_year vor FIRST_YEAR schreibt in eigene Dateien (history_paths), data/matches.csv bleibt unberührt."""
    t0 = time.time()
    matches_path, state_path = history_paths(first_year)
    today = date.today()
    years = list(range(first_year, today.year + 1))

    sack_rows, tml_rows, tuk_rows, espn_rows, players, cutoffs, tuk_missing = [], [], [], [], {}, {}, {}
    for tour in tours:
        log(f"[{tour.upper()}] Sackmann (Mirror) ...")
        sackmann.download(years, force=full, tour=tour, levels=levels)
        rows = sackmann.load(years, tour=tour, levels=levels)
        players[tour] = sackmann.load_players(tour)
        cutoffs[tour] = max((r['tourney_date'] for r in rows), default=f"{today.year}0101")
        sack_rows += rows
        by_level = {lv: sum(r['level'] == lv for r in rows) for lv in levels}
        log(f"  {len(rows)} Matches ({', '.join(f'{k} {v}' for k, v in by_level.items())}), "
            f"Daten bis Turnierstart {cutoffs[tour]}, {len(players[tour])} Spieler")

        # TennisMyLife: Stats für die Zeit nach dem Sackmann-Ende (ab dem Jahr, in dem Sackmann endet)
        log(f"[{tour.upper()}] TennisMyLife ...")
        tml_years = [y for y in years if y >= int(cutoffs[tour][:4])]
        tml.download(tml_years, tour=tour, levels=levels, max_age_hours=0 if full else TML_MAX_AGE_HOURS)
        rows = tml.load(tml_years, tour=tour, levels=levels)
        tml_rows += rows
        log(f"  {len(rows)} Matches ab {tml_years[0] if tml_years else '-'}, "
            f"mit Stats {sum(1 for r in rows if r.get('w_svpt') not in (None, '', '0'))}")

        log(f"[{tour.upper()}] tennis-data.co.uk ...")
        tuk.download(years[:-1], max_age_hours=0 if full else None, tour=tour)
        tuk.download(years[-1:], max_age_hours=0 if full else 20, tour=tour)
        rows = tuk.load(years, tour=tour)
        tuk_rows += rows
        tuk_missing[tour] = tuk.missing(years, tour=tour)
        log(f"  {len(rows)} Matches" + (f", fehlende Dateien: {tuk_missing[tour]} (ohne diese keine Quoten)"
                                         if tuk_missing[tour] else ""))

        log(f"[{tour.upper()}] ESPN ...")
        espn_start = datetime.strptime(cutoffs[tour], "%Y%m%d").date() - timedelta(days=ESPN_OVERLAP_DAYS)
        loaded = espn.download(espn_start, today, tour=tour,
                               refresh_from=None if full else today - timedelta(days=ESPN_REFRESH_DAYS))
        rows = espn.load(espn_start, today, tour=tour)
        espn_rows += rows
        log(f"  {len(loaded)} Tage geladen, {len(rows)} Matches")

    log("[Märkte] Polymarket/Kalshi als Ergebnisquelle ...")
    tour_index = None
    if set(tours) == {'atp', 'wta'} and 'itf' in levels and os.path.isfile(
            os.path.join(markets.HISTORY_DIR, 'polymarket.parquet')):
        tour_index = TourIndex()
        for rows in (sack_rows, tml_rows, espn_rows):
            for r in rows:
                tour_index.add(r['tour'], known_day(r), r['winner_name'], r['loser_name'])
    market_rows = [r for r in markets.load(levels, log=log, tour_index=tour_index) if r['tour'] in tours]
    rows, stats = build_mod.build(sack_rows, tuk_rows, espn_rows, players, market_rows, tml_rows)
    rows = [r for r in rows if (r.get('level') or 'main') in levels]  # Level aus dem Turniernamen (ESPN, Märkte)
    write_matches(rows, path=matches_path)
    last = max(r['match_date'] or r['tourney_date'] for r in rows)
    state = {
        'updated': datetime.now().isoformat(timespec='seconds'),
        'first_year': first_year,
        'matches': len(rows),
        'last_match_date': last,
        'sackmann_until': cutoffs.get('atp', ''),
        'sackmann_until_by_tour': cutoffs,
        'tuk_missing_years': tuk_missing,
        'mirror_commit': sackmann.MIRROR_COMMIT,
        'levels': list(levels),
        'by_level_source': _coverage(rows),
        **stats,
    }
    with open(state_path, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)

    log(f"{len(rows)} Matches gespeichert in {matches_path} "
        f"(Sackmann {stats['sackmann']}, TennisMyLife {stats['tml']}, tennis-data {stats['tuk']}, "
        f"ESPN {stats['espn']}, "
        f"Duplikate {stats['duplicates']}, mit Quoten {stats['with_odds']}), letztes Match {last}, "
        f"bereinigt: {stats.get('renamed_players', 0)} Namen vereinheitlicht, "
        f"{stats.get('clean_duplicates', 0)} Doppel-Einträge, {stats.get('clean_odds_removed', 0)} Quoten, "
        f"{stats.get('clean_surface_filled', 0)} Untergründe; "
        f"{time.time() - t0:.0f}s")
    # Namen, die sich keinem Spieler zuordnen ließen, nie still übernehmen: Sie stehen als eigene Spieler ohne Historie
    # im Datensatz und verfälschen Elo und Features ihrer Gegner (Issue #40)
    for tour, name, n in stats.get('unresolved_names', []):
        log(f"WARNUNG: Kurzform ohne Zuordnung, steht als eigener Spieler im Datensatz: {name} ({tour}, {n} Matches). "
            f"Bitte in src/sources/aliases.csv eintragen.")
    for tour, day, tourney, winner, loser in stats.get('contradicted_odds', []):
        log(f"  Quoten geleert, Kalshi und Polymarket widersprechen: {day} {tourney}, {winner} - {loser} ({tour})")
    unused = []
    for tour, day, tourney, different, n in stats.get('late_ranks', []):
        if tour in tml.LATE_RANKS:
            unused.append(f"{tourney} ({different} von {n})")
        else:
            log("WARNUNG: Ränge von TennisMyLife weichen von tennis-data ab, vielleicht aus einer Liste nach dem Turnier "
                f"(#179): {tourney} ab {day} ({tour}, {different} von {n})")
    if unused:
        log("  WTA-Ränge aus tennis-data, TennisMyLife führt dort eine andere Rangliste: " + ", ".join(unused))
    if stats.get('ranks_without_tuk'):
        log(f"  WTA-Ränge ohne Gegenstück bei tennis-data, aus dem letzten früheren Match: {stats['ranks_without_tuk']}")
    if stats.get('tuk_unmatched_names'):
        log(f"tennis-data-Zeilen vor dem Sackmann-Ende ohne Gegenstück (Quoten fehlen dort): {stats.get('tuk_unmatched', 0)}, "
            "am häufigsten " + ", ".join(f"{name} ({tour}, {n})" for tour, name, n in stats['tuk_unmatched_names'][:8]))
    return state


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--full", action="store_true", help="alles neu laden")
    parser.add_argument("--first-year", type=int, default=FIRST_YEAR,
                        help=f"erstes Jahr (Standard {FIRST_YEAR}); früher: eigene Datei data/matches_from<jahr>.csv "
                             f"für #53, data/matches.csv bleibt unberührt")
    parser.add_argument("--tours", default=",".join(TOURS), help="Kommagetrennt: atp, wta")
    parser.add_argument("--levels", default=",".join(LEVELS), help="Kommagetrennt: main, challenger, itf")
    args = parser.parse_args()
    update(full=args.full, first_year=args.first_year, tours=tuple(t.strip() for t in args.tours.split(",") if t.strip()),
           levels=tuple(lv.strip() for lv in args.levels.split(",") if lv.strip()))
