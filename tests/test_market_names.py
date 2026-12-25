"""Markt-Identitäten (#41) und unbekannte ITF-Touren (#28), ohne Netz oder Rohdaten."""
import pandas as pd
import pytest

from src.evaluation.timing import eligible_history
from src.sources import build, markets
from src.sources.market_names import TourIndex, known_day, manual_aliases, resolve_markets
from tests._rows import match_row


def fixture(a, b='Alma Reed', day='20260615', source='kalshi', event='M15 Delta'):
    return match_row(source, a, b, day, event, event, level='itf', round='', score='')


def archive(a, day='20260415'):
    return fixture(a, 'Rene Birk', day, 'sackmann')


def resolve(ref, rows, people=()):
    reg = build.NameRegistry()
    for r in ref:
        reg.add_full(r['winner_name'], reference=True)
    return resolve_markets(ref, rows, reg, people)


def test_old_weak_mapping_audited_but_not_applied():
    rows, stats = build.build([archive('Eduardo Nava')], [], [], market_rows=[fixture('Emilio Nava')])
    assert [r['winner_name'] for r in rows] == ['Eduardo Nava', 'Emilio Nava']
    assert ['atp', 'Emilio Nava', 'Eduardo Nava', 'Emilio Nava', 1] in stats['market_names']


def test_later_market_duplicate_cannot_merge_archive_histories():
    def run(markets):
        sack = [archive('Lina Hazel Baxter', '20240506'), archive('Lina Baxter', '20260601')]
        return build.build(sack, [], [], market_rows=markets)[0]

    before = run([])
    after = run([fixture('Lina Hazel Baxter', 'Rene Birk', '20260603')])
    assert before[0] == after[0]
    assert [r['winner_name'] for r in after] == ['Lina Hazel Baxter', 'Lina Baxter']


@pytest.mark.parametrize('old,new', [('Arthur Fils', 'Arthur Fery'), ('Jia Jing Lu', 'Jing Jing Lu'),
                                     ('Menelaos Efstathiou', 'Melios Efstathiou'), ('Xin Yu Wang', 'Xiyu Wang'),
                                     ('Martin Miller Jr', 'Mario Miles Jr'), ('Alex Reed', 'Alexander Reed')])
def test_no_guess_by_initial_or_similarity(old, new):
    r = fixture(new)
    resolve([archive(old)], [r])
    assert r['winner_name'] == new


def test_unique_active_rotation_does_not_depend_on_future_or_input_order():
    for ref, extra in [([], []), ([archive('Xinyu Wang', '20260701')], [fixture('Xinyu Wang', day='20260710')])]:
        r = fixture('Wang Xinyu')
        resolve([archive('Xin Yu Wang')] + ref, extra + [r])
        assert r['winner_name'] == 'Xin Yu Wang'


def test_archive_spelling_wins_even_if_a_market_variant_was_seen_first():
    rows = [fixture('Lina de Vega', day='20250203'), fixture('Lina de Vega')]
    resolve([archive('Lina De Vega')], rows)
    assert [r['winner_name'] for r in rows] == ['Lina de Vega', 'Lina De Vega']


def test_middle_name_only_if_unique_and_no_other_archive_entry():
    r = fixture('Lina Baxter')
    resolve([archive('Lina Jane Baxter')], [r])
    assert r['winner_name'] == 'Lina Jane Baxter'
    for other in ['Lina Paige Baxter', 'Lina Baxter']:
        r = fixture('Lina Baxter')
        resolve([archive('Lina Jane Baxter'), archive(other)], [r])
        assert r['winner_name'] == 'Lina Baxter'


def test_same_opponent_is_insufficient_with_different_initial_or_event():
    for other in [fixture('Nina Baxter', source='polymarket'),
                  fixture('Lina Meister', source='polymarket'),
                  fixture('Liana Baxter', source='polymarket', event='M15 Alpha')]:
        r = other.copy()
        resolve([archive('Lina Baxter')], [fixture('Lina Baxter'), r])
        assert r == other


def test_two_market_labels_alone_do_not_imply_a_conflict():
    rows = [fixture('Lina De Vega'), fixture('Lina De Vega', source='polymarket', event='ITF Delta')]
    resolve([archive('Lina de Vega')], rows)
    assert [r['winner_name'] for r in rows] == ['Lina de Vega', 'Lina de Vega']


def test_observed_conflict_blocks_later_links_without_rewriting_the_past():
    rows = [fixture('Lina De Vega', day='20260612'),
            fixture('Lina De Vega'), fixture('Lina de Vega', 'Andrea Mills', event='M15 Alpha'),
            fixture('Lina De Vega', day='20260617')]
    resolve([archive('Lina de Vega')], rows)
    assert [r['winner_name'] for r in rows] == ['Lina de Vega', 'Lina De Vega', 'Lina de Vega', 'Lina De Vega']


@pytest.mark.parametrize('name,known,blocked', [('Vega Lina', 'Lina Vega', True), ('Lina De Vega', 'Lina de Vega', False)])
def test_different_provider_labels_alone_cannot_permanently_block_a_name(name, known, blocked):
    """Unterscheidet sich nur die Schreibung, sperren sie auch den Tag nicht."""
    rows = [fixture(name), fixture(known, 'Andrea Mills', source='polymarket', event='ITF Delta'),
            fixture(name, day='20260617')]
    resolve([archive(known)], rows)
    assert [r['winner_name'] for r in rows] == [name if blocked else known, known, known]


def test_conflict_compares_labels_only_within_one_source():
    """Polymarket führt beide Schreibweisen am selben Turnier. Dass Kalshi es anders nennt, ist kein Konflikt."""
    rows = [fixture('Vega Lina', 'Ada Blue', source='polymarket', event='Delta'),
            fixture('Lina Vega', 'Andrea Mills', source='polymarket', event='Delta'),
            fixture('Lina Vega', 'Andrea Mills', event='ATP Challenger Delta'),
            fixture('Vega Lina', day='20260617')]
    resolve([archive('Lina Vega')], rows)
    assert rows[-1]['winner_name'] == 'Lina Vega'


def test_one_source_with_both_names_at_two_events_wins_over_the_same_match():
    """Kalshi führt Liana und Lina am selben Tag an zwei Orten. Dann hilft auch dasselbe Match bei Polymarket nicht."""
    rows = [fixture('Liana Baxter'), fixture('Lina Baxter', 'Ada Blue', event='M15 Alpha'),
            fixture('Lina Baxter', source='polymarket', event='ITF Delta'), fixture('Liana Baxter', day='20260620')]
    resolve([archive('Lina Baxter')], rows)
    assert [r['winner_name'] for r in rows] == ['Liana Baxter', 'Lina Baxter', 'Lina Baxter', 'Liana Baxter']


@pytest.mark.parametrize('first', [False, True])
def test_opponent_already_linked_counts_as_the_same_opponent(first):
    """'Elmo Moeller' und 'Elmo Moller' ähneln sich zu wenig. Sind sie schon verknüpft, ist es derselbe Gegner."""
    def day(d, a, b):
        return [fixture(a, 'Elmo Moeller', d), fixture(b, 'Elmo Moller', d, 'polymarket', 'ITF Delta')]

    before = day('20260610', 'Ada Blue', 'Ada Blue') + day('20260611', 'Andrea Mills', 'Andrea Mills')
    rows = (before if first else []) + day('20260615', 'Vega Lina', 'Lina Vega')
    resolve([archive('Lina Vega'), archive('Elmo Moller')], rows)
    assert rows[-2]['winner_name'] == ('Lina Vega' if first else 'Vega Lina')


@pytest.mark.parametrize('dob,two', [('20080617', True), ('20060405', False), ('', False), (None, False)])
def test_two_birth_dates_in_the_player_list_are_two_people(dob, two):
    """
    Polymarket kürzt 'Pablo Rios Longo' zu 'Pablo Rios'. So heißt aber ein anderer Spieler der Liste. Ohne zweites
    Geburtsdatum ist das offen: Die Liste führt manche Spieler doppelt.
    """
    rows = [fixture('Pablo Rios Longo'), fixture('Pablo Rios', source='polymarket', event='ITF Delta')]
    resolve([archive('Pablo Rios')], rows, [('Pablo Rios', '20060405'), ('Pablo Rios Longo', dob)])
    assert rows[0]['winner_name'] == ('Pablo Rios Longo' if two else 'Pablo Rios')


def test_winner_does_not_influence_the_names():
    """Kein Blick auf das Ergebnis: Sieger und Verlierer in jeder Zeile vertauscht ergibt dieselbe Zuordnung."""
    def rows():
        return [fixture('Liana Baxter', 'Alma Reed'), fixture('Alma Reed', 'Lina Baxter', source='polymarket', event='ITF Delta'),
                fixture('Ada Blue', 'Vega Lina'), fixture('Lina Vega', 'Ada Blue', source='polymarket', event='ITF Delta'),
                fixture('Andrea Mills', 'Liana Baxter', '20260616'), fixture('Vega Lina', 'Andrea Mills', '20260617')]

    ref = [archive('Lina Baxter'), archive('Lina Vega'), fixture('Rene Birk', 'Lina Vega', '20260615', 'tml')]
    turned = [{**r, 'winner_name': r['loser_name'], 'loser_name': r['winner_name']} for r in rows()]
    plain = rows()
    resolve(ref, plain)
    resolve([{**r, 'winner_name': r['loser_name'], 'loser_name': r['winner_name']} for r in ref], turned)
    assert [(r['winner_name'], r['loser_name']) for r in plain] == [(r['loser_name'], r['winner_name']) for r in turned]
    assert plain[0]['winner_name'] == 'Lina Baxter' and plain[2]['loser_name'] == 'Lina Vega'


@pytest.mark.parametrize('day,name', [('20260615', 'Vega Lina'), ('20260616', 'Lina Vega')])
def test_reference_row_of_the_same_day_is_not_known_yet(day, name):
    """Ein Match vom selben Tag macht einen Namen erst ab dem nächsten Tag bekannt."""
    rows = [fixture('Vega Lina', day=day)]
    resolve([{**fixture('Lina Vega', 'Rene Birk', '20260615', 'tml'), 'tourney_date': '20260614'}], rows)
    assert rows[0]['winner_name'] == name


def test_reference_source_with_match_day_confirms_like_a_second_venue():
    rows = [fixture('Liana Baxter')]
    tml = {**fixture('Lina Baxter', source='tml', event='Delta'), 'tourney_date': '20260614'}
    resolve([archive('Lina Baxter'), tml], rows)
    assert rows[0]['winner_name'] == 'Lina Baxter'


def test_market_rows_follow_an_archive_with_two_spellings():
    """Das Archiv führt 'Hee Rae Baxter' und 'Heerae Baxter', der Datensatz nur eine davon. Andere Buchstaben bleiben."""
    rows, _ = build.build([archive('Hee Rae Baxter', '20250415'), archive('Heerae Baxter')], [], [],
                          market_rows=[fixture('Heerae Baxter', 'Ada Blue'), fixture('Heera Baxter', 'Andrea Mills')])
    assert [r['winner_name'] for r in rows] == ['Hee Rae Baxter', 'Hee Rae Baxter', 'Hee Rae Baxter', 'Heera Baxter']


@pytest.mark.parametrize('opponent', ['Alma Reed', 'ALMA REED', 'Reed Alma', 'Alma Jane Reed'])
@pytest.mark.parametrize('name,known,weak', [
    ('LINA DE VEGA', 'Lina de Vega', False), ('Vega Lina', 'Lina Vega', False), ('Lina Baxter', 'Lina Jane Baxter', False),
    ('Liana Baxter', 'Lina Baxter', True), ('Lina Moreno', 'Lina Moreno-Diaz', True)])
def test_same_match_at_two_venues_links_spellings_despite_different_labels(name, known, weak, opponent):
    """
    Gleicher Tag, gleicher Gegner: 'M15 Delta' und 'ITF Delta' sind dasselbe Turnier (#41). Weichen beide Spieler nur
    ungefähr ab, reicht das nicht.
    """
    rows = [fixture(name), fixture(known, opponent, source='polymarket', event='ITF Delta')]
    resolve([archive(known)], rows)
    linked = not (weak and opponent == 'Alma Jane Reed')
    assert [r['winner_name'] for r in rows] == [known if linked else name, known]


def test_sponsor_label_links_but_two_itf_places_do_not():
    for ours, theirs, target in [('ATP Umag', 'Croatia Open, Qualification', 'Lina Baxter'),
                                 ('W35 Bol', 'ITF Bol', 'Lina Baxter'),
                                 ('M15 Delta', 'ITF Alpha', 'Liana Baxter')]:
        r = fixture('Liana Baxter', event=ours)
        resolve([archive('Lina Baxter')], [r, fixture('Lina Baxter', source='polymarket', event=theirs)])
        assert r['winner_name'] == target


def test_weak_similarity_needs_one_player_per_venue_and_never_joins_two_archive_players():
    """Geschwister: Führt eine Quelle beide gegen denselben Gegner oder das Archiv beide Namen, bleibt es getrennt."""
    r = fixture('Liana Baxter')
    resolve([archive('Lina Baxter')], [r, fixture('Lina Baxter', source='polymarket', event='ITF Delta'),
                                       fixture('Livia Baxter', source='polymarket', event='ITF Delta')])
    assert r['winner_name'] == 'Liana Baxter'
    r = fixture('Liana Baxter')
    resolve([archive('Lina Baxter'), archive('Liana Baxter')],
            [r, fixture('Lina Baxter', source='polymarket', event='ITF Delta')])
    assert r['winner_name'] == 'Liana Baxter'


def test_one_shared_name_part_needs_the_same_match_on_two_days():
    """'Elmer Moller' und 'Elmer Moeller' schon, 'Youna Kim' und 'Cherry Kim' nach einem gemeinsamen Match nicht."""
    def day(d, opponent, event='ITF Delta'):
        return [fixture('Elmo Moeller', opponent, d), fixture('Elmo Moller', opponent, d, 'polymarket', event)]

    rows = day('20260615', 'Alma Reed') + day('20260616', 'Ada Blue') + [fixture('Elmo Moeller', day='20260620')]
    resolve([archive('Elmo Moller')], rows)
    assert [r['winner_name'] for r in rows if r['source'] == 'kalshi'] == ['Elmo Moeller', 'Elmo Moller', 'Elmo Moller']
    for second in (day('20260615', 'Ada Blue'), day('20260616', 'Ada Blue', 'M15 Alpha')):  # selber Tag, anderer Ort
        rows = day('20260615', 'Alma Reed') + second
        resolve([archive('Elmo Moller')], rows)
        assert {r['winner_name'] for r in rows if r['source'] == 'kalshi'} == {'Elmo Moeller'}


def test_only_spelling_differs_no_activity_limit():
    """'HAYOUNG CHUNG' ist wie 'Hayoung Chung' derselbe Name. Eine andere Reihenfolge ist es nicht."""
    for new, target in [('LINA BAXTER', 'Lina Baxter'), ('Lina-Baxter', 'Lina Baxter'), ('Baxter Lina', 'Baxter Lina')]:
        r = fixture(new)
        resolve([archive('Lina Baxter', '20230501')], [r])
        assert r['winner_name'] == target
    for day, target in [('20230501', 'LINA BAXTER'), ('20260415', 'Lina-Baxter')]:
        r = fixture('LINA BAXTER')
        resolve([archive('Lina Baxter', '20230501'), archive('Lina-Baxter', day)], [r])
        assert r['winner_name'] == target  # zwei alte Archivnamen: nicht raten, sonst zählt der aktive


def test_variant_of_a_variant_reaches_the_archive_name():
    """Kalshi kürzt, Polymarket schreibt mit Bindestrich, das Archiv ohne: Ziel ist der Archivname."""
    rows = [fixture('Lina Moreno'), fixture('Lina Moreno-de la Rey', source='polymarket', event='ITF Delta')]
    resolve([archive('Lina Moreno De La Rey')], rows)
    assert [r['winner_name'] for r in rows] == ['Lina Moreno De La Rey'] * 2


def test_two_new_spellings_of_one_match_become_one_player_forward_only():
    rows = [fixture('Dario Pal', day='20260610'), fixture('Dario Pal-Kern'),
            fixture('Dario Pal', source='polymarket', event='ITF Delta'), fixture('Dario Pal-Kern', day='20260620')]
    resolve([archive('Alma Reed')], rows)
    assert [r['winner_name'] for r in rows] == ['Dario Pal'] * 4  # zuerst bekannt
    rows = [fixture('Dario Pal-Kern', day='20260610'), fixture('Dario Pal-Kern'),
            fixture('Dario Pal', source='polymarket', event='ITF Delta')]
    for order in (rows, rows[::-1]):
        batch = [r.copy() for r in order]
        resolve([archive('Alma Reed')], batch)
        assert {r['winner_name'] for r in batch} == {'Dario Pal-Kern'}


def test_inactive_ambiguous_clash_and_self_match_stay_separate():
    for ref, extra, opponent in [
        ([archive('Xin Yu Wang', '20250201')], [], 'Ada Blue'),
        ([archive('Xin Yu Wang'), archive('Xinyu Wang')], [], 'Ada Blue'),
        ([archive('Xin Yu Wang')], [fixture('Xin Yu Wang', event='M15 Kappa')], 'Ada Blue'),
        ([archive('Xin Yu Wang')], [], 'Xin Yu Wang'),
    ]:
        r = fixture('Wang Xinyu', opponent)
        resolve(ref, [r] + extra)
        assert r['winner_name'] == 'Wang Xinyu'


def test_second_source_corroborates_variant_only_forward_and_not_two_archive_players():
    ref = [archive('Lina Baxter')]
    r = fixture('Liana Baxter', source='polymarket')
    earlier = fixture('Liana Baxter', day='20260601')
    resolve(ref, [r, fixture('Lina Baxter'), earlier])
    assert earlier['winner_name'] == 'Liana Baxter'  # spätere Belege niemals rückdatieren
    r = fixture('Liana Baxter', source='polymarket')
    resolve(ref, [r, fixture('Lina Baxter')])
    assert r['winner_name'] == 'Lina Baxter'
    r = fixture('Liana Baxter', source='polymarket')
    resolve(ref + [archive('Liana Baxter')], [r, fixture('Lina Baxter')])
    assert r['winner_name'] == 'Liana Baxter'


def test_manual_aliases_scoped_to_tour():
    assert manual_aliases()['wta', 'Sanders S.'] == ('Storm Hunter', '')
    assert ('atp', 'Sanders S.') not in manual_aliases()


def test_new_aliases_cannot_change_the_dev_window():
    """
    Nur diese sechs Aliase gelten in allen Jahren, sie stecken schon in den Daten hinter allen Messungen. Ein weiterer
    ohne `since` ab 2025 ändert womöglich 2021–2024: erst nach docs/EXPERIMENTS.md messen, dann hier aufnehmen (#41).
    """
    assert {k for k, (_, since) in manual_aliases().items() if since < '2025'} == {
        ('atp', 'Barrios M.'), ('atp', 'Schwaerzler J.J.'), ('wta', 'Gavrilova D.'), ('wta', 'Kozlova K.'),
        ('wta', 'Kuzmova V.'), ('wta', 'Sanders S.')}


@pytest.mark.parametrize('source', ['sackmann', 'tml'])
def test_alias_leaves_rows_before_its_first_year(source, monkeypatch):
    """Dieselbe Schreibweise in allen Quellen: 2024 bleibt sie stehen, ab 2025 gilt der Zielname."""
    def rows():
        kw = {'level': 'itf', 'round': 'R32', 'score': '6-4 6-4'}
        old = [match_row(source, 'Mila Cole', 'Rene Birk', day, 't' + day, 'M15 Alpha', **kw) for day in ('20240610', '20241230')]
        new = [match_row(source, 'Mila Cole', 'Rene Birk', '20250106', 'neu', 'M15 Alpha', **kw)]
        first = [match_row('sackmann', 'Tessa Vane', 'Rene Birk', '20240108', 's', 'M15 Alpha', **kw)]
        market = [fixture('Mila Cole', 'Ada Blue', '20250620')]
        sack, tml = (first + old + new, []) if source == 'sackmann' else (first, old + new)
        return {r['tourney_date']: r['winner_name'] for r in _market_build(sack, tml, market)[0]}

    monkeypatch.setattr(build, 'manual_aliases', dict)
    without = rows()
    monkeypatch.setattr(build, 'manual_aliases', lambda: {('atp', 'Mila Cole'): ('Tessa Vane', '2025')})
    with_alias = rows()
    before = {d: n for d, n in without.items() if d < '2025'}
    assert before == {d: n for d, n in with_alias.items() if d < '2025'} and before['20240610'] == 'Mila Cole'
    assert {n for d, n in with_alias.items() if d >= '2025'} == {'Tessa Vane'}


def test_market_name_never_points_to_an_alias():
    """TML führt 'Jeffrey John Wolf', die Tabelle nennt ihn 'J J Wolf'. Eine dritte Schreibweise muss dort landen."""
    tml = {**fixture('Jeffrey John Wolf', 'Ada Blue', '20260630', 'tml', 'Delta'), 'score': '6-4 6-4', 'round': 'R32'}
    rows, _ = build.build([archive('J J Wolf'), archive('Rene Birk')], [], [], tml_rows=[tml],
                          market_rows=[fixture('JEFFREY John Wolf', 'Andrea Mills', '20260720')])
    assert {r['winner_name'] for r in rows if r['winner_name'] != 'Rene Birk'} == {'J J Wolf'}


def test_manual_alias_reaches_market_rows_before_the_comparison():
    """'Jeffrey John Wolf' steht im Archiv als 'J J Wolf'. Initialen löst keine Regel auf, das Match stünde doppelt da."""
    tml = {**fixture('J J Wolf', 'Rene Birk', '20260630', 'tml', 'Delta'), 'score': '6-4 6-4', 'round': 'R32'}
    rows, _ = build.build([archive('J J Wolf'), archive('Rene Birk')], [], [], tml_rows=[tml],
                          market_rows=[fixture('Jeffrey John Wolf', 'Rene Birk', '20260630', event='M15 Delta')])
    assert [r['source'] for r in rows if r['match_date'] == '20260630'] == ['tml']


def test_itf_requires_two_known_players_on_one_tour_strictly_before_market():
    index = TourIndex()
    index.add('atp', '20260510', 'Lino Mori', 'Sven Adler')
    index.add('wta', '20260601', 'Lino Mori', 'Cara Reed')
    assert index.resolve('Mori Lino', 'Sven Adler', '20260510') is None
    assert index.resolve('Mori Lino', 'Sven Adler', '20260511') == 'atp'
    assert index.resolve('Mori Lino', 'Sven Adler', '20260602') is None
    assert index.resolve('Lino Mori', 'Unknown Name', '20260511') is None
    assert index.resolve('Cara Reed', 'Sven Adler', '20260602') is None
    assert known_day(archive('Lino Mori', '20260510')) == '20260526'


def history():
    return pd.DataFrame([dict(tour=None, level='itf', tourney='ITF Delta', event_id='1',
                              player_a='Lino Mori', player_b='Sven Adler', winner='a',
                              start_time_utc='2026-06-03')])


def test_pm_only_itf_without_tour_and_both_tours_in_timing():
    h = history()
    index = TourIndex()
    index.add('atp', '20260501', 'Lino Mori', 'Sven Adler')
    assert markets.market_rows(h, 'polymarket', index)[0]['tour'] == 'atp'
    assert not markets.market_rows(h, 'kalshi', index)
    assert not markets.market_rows(h.assign(level='main'), 'polymarket', index)
    assert not markets.market_rows(h.assign(winner=None), 'polymarket', index)
    assert not markets.market_rows(h.assign(start_time_utc=pd.NaT), 'polymarket', index)
    assert markets.market_rows(h.assign(tour='wta'), 'polymarket', index)[0]['tour'] == 'wta'
    preds = pd.DataFrame([['atp', '20260501', 'Lino Mori', 'Sven Adler'],
                          ['wta', '20260701', 'Lino Mori', 'Cara Reed']],
                         columns=['tour', 'date', 'player_a', 'player_b'])
    assert eligible_history(h, 'polymarket', preds).tour.tolist() == ['atp']
    assert eligible_history(h, 'polymarket', preds.iloc[:1]).empty
    assert h.tour.isna().all()


@pytest.mark.parametrize('venue', ['kalshi', 'polymarket'])
def test_pro_singles_filter(venue):
    h = history().assign(tour='atp')
    for title in ('Delta Juniors', 'Wimbledon Boys', 'U18 Final', 'X Doubles', 'Exhibition', 'Six Kings Slam'):
        assert not markets.market_rows(h.assign(tourney=title), venue)
    for name in ('A / B', 'A & B', None, float('nan')):
        assert not markets.market_rows(h.assign(player_b=name), venue)
    assert markets.market_rows(h.assign(tourney='Next Gen ATP Finals'), venue)


def _market_build(sack, tml, rows):
    return build.build(sack, [], [], market_rows=rows, tml_rows=tml)


def test_market_duplicate_found_after_names_are_unified():
    """TML lehrt 'Mimi Vex' = 'Mingge Vex'. Die Markt-Zeile unter dem Archivnamen ist danach dasselbe Match (#40)."""
    score = '6-4 6-3'
    sack = [match_row('sackmann', 'Mingge Vex', 'Rene Birk', '20260601', 's', 'M15 Alpha', level='itf', round='R32', score=score)]
    tml = [match_row('tml', 'Mimi Vex', 'Rene Birk', '20260601', 't', 'M15 Alpha', level='itf', round='R32', score=score),
           match_row('tml', 'Alma Reed', 'Mimi Vex', '20260713', 't', 'Delta', round='R32', score='6-1 6-1')]
    rows, stats = _market_build(sack, tml, [fixture('Alma Reed', 'Mingge Vex', '20260713', event='ATP Delta'),
                                            fixture('Alma Reed', 'Mingge Vex', '20260713', 'polymarket', 'Delta Open')])
    assert [(r['source'], r['winner_name'], r['loser_name']) for r in rows] == [
        ('sackmann', 'Mingge Vex', 'Rene Birk'), ('tml', 'Alma Reed', 'Mingge Vex')]
    assert stats['renamed_duplicates'] == 1 and stats['duplicates'] == 2  # Polymarket fiel schon gegen Kalshi weg
    assert [stats.get(k, 0) for k in ('kalshi', 'polymarket', 'kalshi_duplicates', 'polymarket_duplicates')] == [0, 0, 1, 1]


@pytest.mark.parametrize('winner_short', [True, False])
def test_market_duplicate_without_common_surname(winner_short):
    """'Juan Marlin' und 'Juan Cruz Marlin Lozano' haben keinen gemeinsamen Nachnamen, der Gegner verbindet sie (#40)."""
    def pair(name):
        return (name, 'Alma Reed') if winner_short else ('Alma Reed', name)
    tml = [match_row('tml', *pair('Juan Cruz Marlin Lozano'), '20260713', 't', 'Delta', round='R32', score='6-1 6-1')]
    rows, _ = _market_build([archive('Rosa Lind')], tml, [fixture(*pair('Juan Marlin'), '20260714', event='ATP Delta')])
    assert [r['source'] for r in rows] == ['sackmann', 'tml']
    assert 'Juan Marlin' not in {n for r in rows for n in (r['winner_name'], r['loser_name'])}


def test_rematch_at_next_event_stays():
    """Kennt das Archiv nur den Turnierstart, trennt der Turniername das Match von der Neuauflage zwei Wochen später."""
    sack = [match_row('sackmann', 'Maria Fernanda Holm Garcia', 'Alma Reed', '20260601', 's', 'W15 Brasilia', level='itf',
                      round='R32', score='6-0 6-2')]
    rows, stats = _market_build(sack, [], [fixture('Maria Holm', day='20260603', event='W15 Brasilia'),
                                           fixture('Maria Holm', day='20260616', event='W15 Luque'),
                                           fixture('Maria Holm', day='20260616', source='polymarket', event='ITF Luque')])
    assert [(r['source'], r['tourney_name'], r['match_date']) for r in rows] == [
        ('sackmann', 'W15 Brasilia', '20260603'), ('kalshi', 'W15 Luque', '20260616')]
    assert stats['renamed_duplicates'] == 1
