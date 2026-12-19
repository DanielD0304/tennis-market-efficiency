"""Public tennis schedule. No order placement, browser scraping or training-data refresh."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from functools import lru_cache
import re
from zoneinfo import ZoneInfo

import requests

from .archive import key

BERLIN = ZoneInfo('Europe/Berlin')
API = 'https://api.elections.kalshi.com/trade-api/v2/'
SERIES = {'ATP': 'atp', 'WTA': 'wta', 'ATPCHALLENGER': 'atp', 'WTACHALLENGER': 'wta',
          'ITFM': 'atp', 'ITFW': 'wta'}


def fetch(path, **params):
    try:
        response = requests.get(API + path, params=params, timeout=(3, 5))
        response.raise_for_status()
        return response.json()
    except (requests.RequestException, ValueError):
        return {}


def fixtures(series, status):
    payload = fetch('events', series_ticker=f'KX{series}MATCH', status=status,
                    with_nested_markets='true', with_milestones='true', limit=100 if status == 'open' else 24)
    events = {e['event_ticker']: e for e in payload.get('events', [])}
    rows = []
    for item in payload.get('milestones', []):
        info = item.get('details', {})
        event = events.get(info.get('main_game_event_ticker'))
        if not event or len(event.get('markets', [])) != 2:
            continue
        a, b = event['markets']
        try:
            start = datetime.fromisoformat(item['start_date'].replace('Z', '+00:00')).astimezone(BERLIN)
            today = datetime.now(BERLIN).date()
            first = today - timedelta(days=7) if status == 'settled' else today
            if not (first <= start.date() <= today + timedelta(days=7)):
                continue
            if status == 'settled':
                if b.get('result') == 'yes':
                    a, b = b, a
                if a.get('result') != 'yes':
                    continue
                state = 'Final'
            elif info.get('status') in ('not_started', 'SCH', 'scheduled'):
                state = 'Upcoming' if start > datetime.now(BERLIN) else 'Pending'
            elif info.get('status') in ('in_progress', 'live', 'LIVE', '1st_set', '2nd_set', '3rd_set'):
                state = 'Live'
            else:
                state = 'Pending'
            title = re.sub(r'^(?:WTA|ATP) (?:Challenger )?', '', info.get('tournament_name') or series)
            level = 'itf' if series.startswith('ITF') else 'challenger' if 'CHALLENGER' in series else 'main'
            rows.append(dict(id=item['id'], date=start.date().isoformat(), time=start.strftime('%H:%M'),
                             tour=SERIES[series], level=level, event=title, round=info.get('round', ''),
                             a=a['yes_sub_title'], b=b['yes_sub_title'], status=state, score='',
                             competitor=a.get('custom_strike', {}).get('tennis_competitor'),
                             best=int(info.get('best_of') or 3)))
        except (ValueError, KeyError, TypeError):
            continue
    return rows, 'events' in payload and (not events or bool(payload.get('milestones')))


def add_scores(rows):
    by_id = {r['id']: r for r in rows if r['status'] != 'Upcoming'}
    ids = list(by_id)
    for i in range(0, len(ids), 20):
        data = fetch('live_data/batch', milestone_ids=ids[i:i+20])
        for item in data.get('live_datas', []):
            row = by_id.get(item.get('milestone_id'))
            d = item.get('details', {})
            if not row or not row['competitor'] or row['competitor'] not in (
                    d.get('competitor1_id'), d.get('competitor2_id')):
                continue
            a, b = (1, 2) if row['competitor'] == d.get('competitor1_id') else (2, 1)
            sets = zip(d.get(f'competitor{a}_round_scores', []), d.get(f'competitor{b}_round_scores', []))
            row['score'] = ' '.join(f"{x.get('score')}-{y.get('score')}" for x, y in sets)
            if row['score'] and row['status'] == 'Pending' and d.get('status') == 'live':
                row['status'] = 'Live'


@lru_cache(maxsize=1)
def schedule(minute):
    with ThreadPoolExecutor(max_workers=6) as pool:
        jobs = [pool.submit(fixtures, series, status) for status in ('open', 'settled') for series in SERIES]
        batches = [job.result() for job in jobs]
    rows = {r['id']: r for batch, ok in batches for r in batch}
    # Batch independently to avoid blocking today's fixtures on yesterday's score lookup.
    values = list(rows.values())
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(add_scores, [values[i:i+20] for i in range(0, len(values), 20)]))
    return list(rows.values()), sum(not ok for _, ok in batches)


def forecast(row, ratings, players, courts):
    tour = row['tour']
    a, ca = players.get((tour, key(row['a'])), (None, ''))
    b, cb = players.get((tour, key(row['b'])), (None, ''))
    title = key(row['event'])
    surface = courts.get((tour, title), '')
    p = None
    if row['status'] == 'Upcoming' and a and b and a != b:
        p = round(ratings.prob(tour, a, b, surface or None, row['best']), 5)
    return dict(row, ca=ca, cb=cb, surface=surface, p=p)
