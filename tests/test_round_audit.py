"""ITF-Matches nach Hauptfeld und Qualifikation (#160) mit erfundenen Namen und Turnieren."""
import pandas as pd
import pytest

from src.odds.rounds import load, round_label
from src.sources import round_audit as ra

SYL = ['ba', 'ce', 'di', 'fo', 'gu', 'ha', 'je', 'ki', 'lo', 'mu']


def name(tag, i):
    return f"{tag}{SYL[i // 10]}{SYL[i % 10]} {SYL[i % 10]}{SYL[i // 10]}{tag.lower()}son".title()


def match(winner, loser, label, day, hour=10, tourney='M15 Alpha', tour='atp', minute=0):
    start = pd.Timestamp(day, tz='UTC') + pd.Timedelta(hours=hour, minutes=minute)
    return {'event_id': f'{tourney}{winner}{loser}{day}', 'tour': tour, 'tourney': tourney, 'start': start,
            'winner': winner, 'loser': loser, 'label': label}


def tournament(tag='Xan', monday='2026-08-03', tourney='M15 Alpha', tour='atp', hour=10, places=32):
    """Ganzes Turnier: zwei Runden Qualifikation (So, Mo), Hauptfeld mit 32 oder 48 Plätzen. -> (Matches, Wahrheit)."""
    day = lambda n: (pd.Timestamp(monday) + pd.Timedelta(days=n)).strftime('%Y-%m-%d')
    out, truth = [], []

    def play(field, label, n, real):
        for i in range(0, len(field), 2):
            out.append(match(field[i], field[i + 1], label, day(n), hour, tourney, tour, minute=i))
            truth.append(real)
        return field[::2]

    q = play([name(tag + 'q', i) for i in range(32)], 'R32', -1, '')
    q = play(q, 'R16', 0, '')
    if places == 48:
        low = play(q + [name(tag, i) for i in range(24)], 'R64', 1, 'R64')
        field = [n for pair in zip(low, [name(tag, i) for i in range(24, 40)]) for n in pair]
    else:
        field = [n for pair in zip(q, [name(tag, i) for i in range(8)]) for n in pair] + [name(tag, i) for i in range(8, 24)]
    for label, n in (('R32', 2), ('R16', 3), ('QF', 4), ('SF', 5), ('F', 6)):
        field = play(field, label, n, label)
    return out, truth


def classes(events):
    return {r['event_id']: (r['klasse'], r['runde'], r['beleg']) for r in ra.classify([dict(e) for e in events])}


def expect(events, truth):
    got = classes(events)
    for e, real in zip(events, truth):
        assert got[e['event_id']][:2] == ((ra.MAIN, real) if real else (ra.QUALI, '')), e


@pytest.mark.parametrize('text, label', [
    ('If A wins the A vs B professional tennis match in the 2026 M25 Alpha Semifinal after a ball has been played, then '
     'the market resolves to Yes.', 'SF'),
    ('If A wins the match in the 2026 W35 Alpha Round Of 32, then the market resolves to Yes.', 'R32'),
    ('If A wins the match in the 2026 M15 Alpha Quarterfinal, then the market resolves to Yes.', 'QF'),
    ('If A wins the match in the 2026 W15 Alpha Qualifiers Round, then the market resolves to Yes.', 'Q'),
    ('If A wins the match in the 2026 M25 Alpha Round after a ball has been played, then the market resolves to Yes.', ''),
    ('', ''), (None, '')])
def test_round_label(text, label):
    assert round_label(text) == label


class Client:
    """Kalshi mit zwei Märkten je Match, der erste ohne Regeltext."""
    def get_json(self, url, params):
        if not url.endswith('/historical/markets'):
            return {'markets': []}
        event = params['series_ticker'] + '-1'
        return {'markets': [{'event_ticker': event, 'rules_primary': None}, {'event_ticker': event, 'rules_primary': 'Text'}]}


def test_load_takes_the_text_of_either_market():
    assert load(Client()) == {'KXITFMATCH-1': 'Text', 'KXITFWMATCH-1': 'Text'}


def test_qualifying_shares_the_labels_of_the_main_draw():
    events, truth = tournament()
    assert {e['label'] for e, real in zip(events, truth) if not real} == {'R32', 'R16'}
    expect(events, truth)


def test_parallel_tournaments_keep_their_own_draw():
    a, ta = tournament('Xan', tourney='M15 Alpha', hour=9)
    b, tb = tournament('Yor', tourney='M15 Beta', hour=10)
    c, tc = tournament('Zel', tourney='M15 Alpha', hour=11, tour='wta')
    expect(a + b + c, ta + tb + tc)


def test_same_place_every_week_with_the_same_players():
    a, ta = tournament('Xan', monday='2026-08-03')
    b, tb = tournament('Xan', monday='2026-08-10')
    expect(a + b, ta + tb)
    assert len({r['ausgabe'] for r in ra.classify(a + b)}) == 2


def test_final_after_the_first_qualifying_matches_of_the_next_week():
    a, ta = tournament('Xan', monday='2026-08-03', hour=10)
    b, tb = tournament('Yor', monday='2026-08-10', hour=9)
    late = match('Zoe Lateson', 'Yve Lateson', 'R32', '2026-08-09', hour=18)
    assert len({r['ausgabe'] for r in ra.classify(a + b + [late])}) == 2
    expect(a + b, ta + tb)


def test_place_with_and_without_its_state():
    events, truth = tournament(tourney='M15 Alpha')
    for e in events[::2]:
        e['tourney'] = 'M15 Alpha, FL'
    expect(events, truth)


def test_main_draw_with_48_places():
    expect(*tournament(places=48))


def test_round_of_64_is_qualifying_in_a_draw_of_32():
    events, truth = tournament()
    extra = match('Early Winnerson', events[0]['winner'], 'R64', '2026-08-01')
    assert classes(events + [extra])[extra['event_id']] == (ra.QUALI, '', 'Bezeichnung')
    expect(events, truth)


def test_missing_quarterfinal_leaves_its_branch_unclear():
    events, _ = tournament()
    qf = next(e for e in events if e['label'] == 'QF')
    got = classes([e for e in events if e is not qf])
    branch = [e for e in events if e['label'] == 'R16' and e['start'].day == 6 and e['winner'] in (qf['winner'], qf['loser'])]
    assert len(branch) == 2 and all(got[e['event_id']][0] == ra.UNCLEAR for e in branch)
    assert not any(k == ra.QUALI for e in events if e is not qf and e['start'].day > 3 for k in got[e['event_id']][:1])


def test_full_round_settles_a_match_without_a_next_one():
    events, _ = tournament()
    lone = match('Lone Winnerson', 'Lone Loserson', 'R16', '2026-08-03')  # der Sieger zog zurück
    assert classes(events + [lone])[lone['event_id']] == (ra.QUALI, '', 'Feld voll')
    gap = next(e for e in events if e['label'] == 'R16' and e['start'].day == 6)
    assert classes([e for e in events if e is not gap] + [lone])[lone['event_id']][0] == ra.UNCLEAR


def test_same_start_time_is_no_order():
    a = match('Anna Alphason', 'Bea Betason', 'R16', '2026-08-06')
    b = match('Anna Alphason', 'Cleo Gammason', 'QF', '2026-08-06')
    assert classes([a, b])[a['event_id']][0] == ra.UNCLEAR


def line(winner, loser, day, source='kalshi', tourney='M15 Alpha', tour='atp', round_=''):
    return {'tour': tour, 'level': 'itf', 'tourney_name': tourney, 'tourney_date': day, 'match_date': day, 'round': round_,
            'winner_name': winner, 'loser_name': loser, 'source': source}


def lines(events, source='kalshi'):
    return [line(e['winner'], e['loser'], e['start'].strftime('%Y%m%d'), source, e['tourney'], e['tour']) for e in events]


def test_rows_take_the_class_of_their_market():
    events, truth = tournament()
    rows = ra.assign(lines(events), ra.classify([dict(e) for e in events]))
    assert [r['runde'] for r in rows] == truth
    assert {r['round'] for r in rows} == {''}, 'die abgeleitete Runde darf nicht in die Spalte des Datensatzes'


def test_row_with_a_corrected_name_still_finds_its_market():
    events, _ = tournament()
    rows = lines(events)
    rows[-1]['winner_name'] = 'Peter ' + rows[-1]['winner_name'].split()[-1]
    assert ra.assign(rows, ra.classify(events))[-1]['runde'] == 'F'


def test_polymarket_rows_follow_the_winner():
    events, truth = tournament()
    rows = lines(events)
    for r in rows[:16]:
        r['source'] = 'polymarket'
    known = ra.classify([dict(e) for e in events[16:]])
    assert {(r['klasse'], r['beleg']) for r in ra.assign(rows, known)[:16]} == {(ra.QUALI, 'Weg')}
    main = next(i for i, real in enumerate(truth) if real == 'R32')
    rows = lines(events)
    rows[main]['source'] = 'polymarket'
    r = ra.assign(rows, ra.classify([e for i, e in enumerate(events) if i != main]))[main]
    assert (r['klasse'], r['runde'], r['beleg']) == (ra.MAIN, 'R32', 'Baum')


def test_polymarket_row_without_any_trace_is_unclear():
    [r] = ra.assign([line('Lone Winnerson', 'Lone Loserson', '20260803', 'polymarket')], [])
    assert (r['klasse'], r['runde'], r['beleg']) == (ra.UNCLEAR, '', '')


@pytest.mark.parametrize('late', ['SF', 'F'])
def test_late_rounds_without_a_label_are_never_qualifying(late):
    events, truth = tournament()
    if late == 'SF':
        events, truth = events[:-1], truth[:-1]  # ohne Finale hat der Sieger kein nächstes Match
    i = truth.index(late)
    rows = lines(events)
    rows[i]['source'] = 'polymarket'
    rest = ra.classify([dict(e) for n, e in enumerate(events) if n != i])
    assert ra.assign(rows, rest)[i]['klasse'] == ra.UNCLEAR
    unnamed = [dict(e, label='' if n == i else e['label']) for n, e in enumerate(events)]
    assert classes(unnamed)[events[i]['event_id']][0] == ra.UNCLEAR


def test_final_is_not_the_qualifying_of_the_next_week():
    a, ta = tournament('Xan', monday='2026-08-03')
    b, _ = tournament('Yor', monday='2026-08-10')
    champion, i = a[-1]['winner'], len(a) - 1
    old = next(e['winner'] for e in b if e['label'] == 'R32' and e['start'].day == 12)  # tritt im Hauptfeld der Folgewoche an
    b = [dict(e, **{k: champion if e[k] == old else e[k] for k in ('winner', 'loser')}) for e in b if e['start'].day >= 12]
    rows = lines(a + b)
    rows[i]['source'] = 'polymarket'
    assert ra.assign(rows, ra.classify([dict(e) for n, e in enumerate(a + b) if n != i]))[i]['klasse'] == ra.UNCLEAR


def test_unclear_market_row_follows_a_polymarket_row():
    events, truth = tournament()
    qf = truth.index('QF')
    gone = [events[qf], next(e for e, k in zip(events, truth) if k == 'R16' and e['winner'] == events[qf]['winner'])]
    known = ra.classify([dict(e) for e in events if e is not gone[1]])
    first = next(i for i, k in enumerate(truth) if k == 'R32' and events[i]['winner'] == gone[1]['winner'])
    assert next(e for e in known if e['event_id'] == events[first]['event_id'])['klasse'] == ra.UNCLEAR
    rows = lines(events)
    rows[events.index(gone[1])]['source'] = 'polymarket'
    out = ra.assign(rows, known)
    assert [r['runde'] for r in out] == truth


def test_archive_rows_keep_their_own_round():
    rows = ra.assign([line('A Alphason', 'B Betason', '20260601', 'sackmann', round_=k) for k in ('R32', 'QF', 'Q2', '')], [])
    assert [(r['klasse'], r['runde']) for r in rows] == [(ra.MAIN, 'R32'), (ra.MAIN, 'QF'), (ra.QUALI, ''), (ra.UNCLEAR, '')]


def test_doubles_need_two_sources_and_a_similar_opponent():
    a = line('Anna Alphason', 'Bea Betason', '20260803')
    b = line('Anna Alphason', 'Beatrix Betason', '20260803', 'polymarket')
    assert ra.doubles([a, b]) == {1} and ra.doubles([b, a]) == {0}, 'gezählt bleibt die Zeile von Kalshi'
    assert ra.doubles([a, {**b, 'loser_name': 'Beaa Betason', 'match_date': '20260804'}]) == {1}
    assert not ra.doubles([a, {**b, 'source': 'kalshi'}])
    assert not ra.doubles([a, {**b, 'loser_name': 'Cleo Gammason'}])
    assert not ra.doubles([a, {**b, 'match_date': '20260806'}])
    assert not ra.doubles([a, {**b, 'tourney_name': 'M15 Beta'}])


def test_next_opponent_with_the_same_first_name_is_no_double():
    a = line('Anna Alphason', 'Bea Betason', '20260803')
    assert not ra.doubles([a, line('Anna Alphason', 'Bea Gammason', '20260804', 'polymarket')])


def test_doubles_reach_the_archive_which_only_knows_the_start():
    a = line('Anna Alphason', 'Bea Betaso', '20260601', 'sackmann', round_='R32')
    b = line('Anna Alphason', 'Bea Betason', '20260603')
    assert ra.doubles([a, b]) == {1} == ra.doubles([{**a, 'match_date': ''}, b])
    assert [r['klasse'] for r in ra.assign([a, b], [])] == [ra.MAIN, ra.DOUBLE]
    assert not ra.doubles([{**a, 'match_date': '20260601', 'tourney_date': '20260531'}, b]), 'echter Spieltag'
    assert not ra.doubles([a, {**b, 'source': 'tml'}]), 'ohne Markt-Zeile ist es kein Fall für diese Prüfung'


def test_check_counts_hits_gaps_and_contradictions():
    events, truth = tournament()
    archive = [line(e['winner'], e['loser'], '20260803', 'sackmann', round_=real) for e, real in zip(events, truth) if real]
    seen, wrong, compared = ra.check(ra.classify([dict(e) for e in events]), archive)
    assert len(compared) == 55 and {e['ausgabe'] for e in compared} == {1}
    assert not wrong and seen[ra.QUALI, '', ''] == 24 and seen[ra.MAIN, 'R32', 'R32'] == 16 and sum(seen.values()) == 55
    archive[0]['round'] = 'R16'
    archive.append(line(events[0]['winner'], events[0]['loser'], '20260803', 'sackmann', round_='R32'))
    _, wrong, _ = ra.check(ra.classify([dict(e) for e in events]), archive)
    assert sorted(k for _, k in wrong) == ['R16', 'R32']
    seen, _, compared = ra.check(ra.classify([dict(e) for e in events]), archive[:5])
    assert not seen and not compared, 'fünf Treffer belegen nicht, dass das Archiv dieses Turnier führt'
    other = [dict(r, tourney_name='M25 Alpha') for r in archive]
    assert not ra.check(ra.classify([dict(e) for e in events]), other)[0], 'anderes Turnier am selben Ort'


def test_rule_without_labels_is_tested_on_hidden_matches():
    events, _ = tournament()
    seen = ra.check_rule(events, share=0.2, seed=1)
    assert sum(seen.values()) == 11
    assert not any({a, b} == {ra.MAIN, ra.QUALI} for a, _, b in seen)


def test_new_names_compare_equal_coverage():
    rows = [('20240701', 'Anna Alphason', 'Bea Betason', ra.MAIN), ('20250701', 'Cleo Gammason', 'Dora Deltason', ra.QUALI),
            ('20260701', 'Cleo Gammason', 'Bea Betason', ra.MAIN), ('20260702', 'Eva Epsilon', 'Fia Zetason', ra.UNCLEAR)]
    df = pd.DataFrame(rows, columns=['tag', 'winner_name', 'loser_name', 'klasse']).assign(tour='wta')
    window = ('0601', '1115')
    assert ra.new_names(df, 2026, window, []) == {'wta': 2}
    assert ra.new_names(df, 2026, window, [ra.QUALI]) == {'wta': 3}, 'aus der Qualifikation bekannt zählt dann nicht'
    assert ra.new_names(df, 2026, window, [ra.QUALI, ra.UNCLEAR]) == {'wta': 1}
    assert ra.new_names(df, 2026, window, [ra.QUALI], [ra.MAIN]) == {'wta': 1}
    assert ra.new_names(df, 2026, window, [ra.QUALI], ['']) == {}
    assert ra.origin(df, 2026, window).loc['wta'].to_dict() == {'mit unklaren Matches': 2}
    assert ra.origin(df, 2025, window).loc['wta'].to_dict() == {'nur ITF-Qualifikation': 2}


def test_main_writes_once_and_leaves_the_matches_alone(tmp_path, capsys):
    events, truth = tournament()
    sides = [(e['winner'], e['loser'], 'a') if i % 2 else (e['loser'], e['winner'], 'b') for i, e in enumerate(events)]
    pd.DataFrame({'event_id': [e['event_id'] for e in events], 'tour': 'atp', 'level': 'itf', 'tourney': 'M15 Alpha',
                  'start_time_utc': [e['start'].isoformat() for e in events], 'player_a': [s[0] for s in sides],
                  'player_b': [s[1] for s in sides], 'winner': [s[2] for s in sides]}).to_parquet(tmp_path / 'kalshi.parquet')
    pd.DataFrame({'event_id': [e['event_id'] for e in events], 'label': [e['label'] for e in events]}
                 ).to_parquet(tmp_path / 'kalshi_rounds.parquet')
    matches, out = tmp_path / 'matches.csv', tmp_path / 'audit.csv'
    old = [line('Anna Alphason', 'Bea Betason', '20250701', 'sackmann', round_='R32')]
    cup = [line('Eva Epsilon', 'Fia Zetason', '20260803', tourney='Alpha Cup Qualifiers')]
    pd.DataFrame(old + lines(events) + cup)[ra.COLUMNS].to_csv(matches, index=False)
    before = matches.read_bytes()
    args = ['--matches', str(matches), '--history', str(tmp_path), '--years', '2025-2026', '--output', str(out)]
    assert ra.main(args) == 0 and matches.read_bytes() == before
    got = pd.read_csv(out, dtype=str, keep_default_na=False)
    assert got['runde'].tolist() == truth and set(got['round']) == {''}
    text = capsys.readouterr().out
    assert "2025 {'atp': 2}" in text and 'Ohne 1 Matches aus Teamwettbewerben' in text
    with pytest.raises(SystemExit):
        ra.main(args)
