"""Read-only, rolling score archive and chronological Elo2 replay."""
from datetime import timedelta
from functools import lru_cache
import re
import threading
import unicodedata

import pandas as pd
from django.conf import settings

from src.chronology import chronological
from src.elo import Elo2, is_retired, is_walkover

COLUMNS = """tour level tourney_id tourney_name tourney_level surface tourney_date match_date
match_num round winner_name loser_name winner_ioc loser_ioc score status best_of PSW PSL BFEW BFEL""".split()
_lock = threading.Lock()


def key(text):
    return re.sub('[^a-z0-9]', '', unicodedata.normalize('NFKD', text.lower()))


def market(row):
    for venue, w, l in [('Pinnacle', row.PSW, row.PSL), ('Betfair', row.BFEW, row.BFEL)]:
        try:
            a, b = float(w), float(l)
            if 1 < a < 10000 and 1 < b < 10000:
                return [round(b / (a + b), 5), venue]
        except ValueError:
            continue


def archive(today):
    root = settings.REPO_ROOT / 'data'
    paths = [root / name for name in ('matches.csv', 'matches_from2005.csv')]
    path = max((p for p in paths if p.exists()), key=lambda p: p.stat().st_mtime, default=None)
    with _lock:
        return _load(path, path.stat().st_mtime_ns if path else None, today)


@lru_cache(maxsize=1)
def _load(path, stamp, today):
    if not path:
        return replay([], today, None)
    # Keep two warm-up years outside the visible year. Limit memory even on the extended CSV.
    start = (today - timedelta(days=1095)).strftime('%Y%m%d')
    parts = []
    try:
        with pd.read_csv(path, dtype=str, keep_default_na=False, usecols=COLUMNS, chunksize=80000) as reader:
            for part in reader:
                part['match_date'] = part.match_date.where(part.match_date != '', part.tourney_date)
                selected = part[part.match_date.between(start, today.strftime('%Y%m%d'))]
                if not selected.empty:
                    parts.append(selected.copy())
    except pd.errors.EmptyDataError:
        return replay([], today, path.name)
    if not parts:
        return replay([], today, path.name)
    frame = chronological(pd.concat(parts))
    return replay(frame.itertuples(index=False), today, path.name)


def replay(rows, today, source):
    cutoff = (today - timedelta(days=364)).isoformat()
    ratings = Elo2()
    players, courts, results = {}, {}, []
    for row in rows:
        tour, a, b, court = row.tour, row.winner_name, row.loser_name, row.surface
        if not a or not b:
            continue
        day = f'{row.match_date[:4]}-{row.match_date[4:6]}-{row.match_date[6:8]}'
        for name, country in [(a, row.winner_ioc), (b, row.loser_ioc)]:
            k = (tour, key(name))
            players[k] = (name, country or players.get(k, ('', ''))[1])
        if court:
            courts[tour, key(row.tourney_name)] = court
        record = {'status': row.status, 'score': row.score}
        walk = is_walkover(record)
        retired = is_retired(record)
        if day >= cutoff:
            p = None if walk else round(ratings.prob(tour, a, b, court or None,
                                                     5 if row.best_of == '5' else 3), 5)
            results.append(dict(date=day, tour=tour, level=row.level, event=row.tourney_name,
                                round=row.round, surface=court, a=a, b=b, ca=row.winner_ioc,
                                cb=row.loser_ioc, p=p, market=market(row), score=row.score,
                                status='W/O' if walk else 'RET' if retired else 'Final'))
        if not walk:
            ratings.update(tour, a, b, court or None, retired, row.tourney_level == 'G')
    results.reverse()
    results.sort(key=lambda m: m['date'], reverse=True)
    return results, ratings, players, courts, source
