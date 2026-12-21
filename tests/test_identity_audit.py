"""Audit der Spieler-Identitäten (#41) mit erfundenen Namen und Turnieren."""
import csv
from datetime import date

import pytest

from src.sources import identity_audit as ia

CUTOFF = '20260601'


def row(winner, loser, day, tour='wta', tid='T1', tname='W35 Monastir', source='polymarket', start=None,
        match_date=None, level='itf', wdob='', ldob=''):
    return {'tour': tour, 'level': level, 'tourney_id': tid, 'tourney_name': tname, 'tourney_date': start or day,
            'match_date': day if match_date is None else match_date, 'winner_name': winner, 'loser_name': loser,
            'winner_dob': wdob, 'loser_dob': ldob, 'source': source}


def run(rows):
    return ia.audit(ia.collect(rows), CUTOFF)


def rows_for(out, name):
    return [r for r in out if r['neu'] == name]


def days(a, b):
    return (date(int(b[:4]), int(b[4:6]), int(b[6:])) - date(int(a[:4]), int(a[4:6]), int(a[6:]))).days


def test_reordered_name_is_candidate():
    out = run([row('Xinyu Wang', 'Quilla Brandt', '20260301', source='sackmann'),
               row('Wang Xinyu', 'Ravi Ostrom', '20260610')])
    [r] = rows_for(out, 'Wang Xinyu')
    assert r['kandidat'] == 'Xinyu Wang' and r['rang'] == 1
    assert 'tokens' in r['belege'] and 'same_player' in r['belege']


def test_small_typo_is_candidate():
    out = run([row('Jana Kolodynska', 'Quilla Brandt', '20260301'),
               row('Jana Kolodinska', 'Ravi Ostrom', '20260610')])
    [r] = rows_for(out, 'Jana Kolodinska')
    assert r['kandidat'] == 'Jana Kolodynska' and r['belege'] == 'edit:1'


def test_similar_but_different_players_stay_apart():
    # Gegenbeispiel aus _same_player: gleicher Vorname, anderer Nachname
    out = run([row('Arthur Fils', 'Quilla Brandt', '20260301', tour='atp'),
               row('Arthur Fery', 'Ravi Ostrom', '20260610', tour='atp')])
    [r] = rows_for(out, 'Arthur Fery')
    assert r['kandidaten'] == 0 and 'kandidat' not in r


def test_only_same_tour():
    out = run([row('Xinyu Wang', 'Quilla Brandt', '20260301', tour='atp'),
               row('Wang Xinyu', 'Ravi Ostrom', '20260610', tour='wta')])
    [r] = rows_for(out, 'Wang Xinyu')
    assert r['kandidaten'] == 0


def test_cutoff_is_inclusive():
    out = run([row('Lena Okafor', 'Quilla Brandt', CUTOFF), row('Mara Ostheim', 'Ravi Ostrom', '20260531')])
    assert rows_for(out, 'Lena Okafor') and not rows_for(out, 'Mara Ostheim')


def test_activity_before_appearance():
    out = run([row('Jana Kolodynska', 'Quilla Brandt', '20250301', wdob='20000101'),
               row('Jana Kolodynska', 'Selma Tarr', '20260301', wdob='20000101'),
               row('Jana Kolodinska', 'Ravi Ostrom', '20260610', wdob='20000101.0')])
    [r] = rows_for(out, 'Jana Kolodinska')
    assert r['kand_letzt_vorher'] == '20260301' and r['kand_erst'] == '20250301'
    assert r['luecke_tage'] == days('20260301', '20260610')
    assert r['kand_12m'] == 1  # der Einsatz von März 2025 liegt mehr als 12 Monate zurück
    assert r['dob'] == 'gleich' and r['nachher_n'] == 0


def test_conflicts_after_appearance_are_retrospective():
    old, new = 'Jana Kolodynska', 'Jana Kolodinska'
    out = run([
        row(old, 'Quilla Brandt', '20260301'),
        row(new, 'Ravi Ostrom', '20260610', start='20260608'),
        # sicher: beide mit echtem Datum, verschiedene Turniere am selben Tag
        row(new, 'Selma Tarr', '20260615', start='20260615'),
        row(old, 'Tilda Voss', '20260615', tid='T2', tname='W50 Hong Kong'),
        # unsicher: der Kandidat hat nur den Turnierstart (TennisMyLife)
        row(new, 'Una Weller', '20260622', start='20260622'),
        row(old, 'Vera Yilmaz', '20260622', tid='T3', tname='W15 Antalya', source='tml', match_date=''),
        # dasselbe Turnier aus zwei Quellen mit anderer ID und anderem Namen
        row(new, 'Wanda Zorn', '20260629', tid='K1', tname='W35 Monastir'),
        row(old, 'Xena Abel', '20260629', tid='P1', tname='ITF Monastir', source='kalshi'),
    ])
    [r] = rows_for(out, new)
    assert r['nachher_n'] == 3
    assert (r['konflikt_sicher'], r['konflikt_unsicher'], r['gleiches_turnier_tage']) == (1, 1, 1)
    assert r['kand_letzt_vorher'] == '20260301'  # spätere Einsätze zählen nicht als Aktivität davor


def test_head_to_head():
    out = run([row('Jana Kolodynska', 'Quilla Brandt', '20260301'),
               row('Jana Kolodinska', 'Jana Kolodynska', '20260610')])
    [r] = rows_for(out, 'Jana Kolodinska')
    assert r['gegeneinander'] == 1


def test_candidates_ranked_by_evidence():
    out = run([row('Jana Kolodynska', 'Quilla Brandt', '20260301'),
               row('Kolodinska J.', 'Ravi Ostrom', '20260301', source='tuk'),
               row('Jana Kolodinska', 'Selma Tarr', '20260610')])
    rs = rows_for(out, 'Jana Kolodinska')
    assert [r['kandidat'] for r in rs] == ['Kolodinska J.', 'Jana Kolodynska']
    assert rs[0]['kandidaten'] == 2 and rs[0]['belege'].startswith('same_player')


def test_hints_for_doubles_and_juniors():
    out = run([row('Amy Brook / Cleo Dunn', 'Eva Fox / Gia Hale', '20260610', tname='W35 Monastir'),
               row('Ines Jolly', 'Kim Lark', '20260611', tname='Junior Wimbledon Girls')])
    assert rows_for(out, 'Amy Brook / Cleo Dunn')[0]['hinweis'] == 'doppel'
    assert rows_for(out, 'Ines Jolly')[0]['hinweis'] == 'junioren'


def test_distance_limit():
    assert ia._distance('kolodynska', 'kolodinska', 2) == 1
    assert ia._distance('arthurfils', 'arthurfery', 2) is None


def test_cli_writes_fresh_file_only(tmp_path, capsys):
    matches = tmp_path / 'matches.csv'
    with open(matches, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=ia.FIELDS)
        w.writeheader()
        w.writerow(row('Xinyu Wang', 'Quilla Brandt', '20260301'))
        w.writerow(row('Wang Xinyu', 'Ravi Ostrom', '20260610'))
    output = tmp_path / 'audit.csv'
    args = ['--matches', str(matches), '--cutoff', CUTOFF, '--output', str(output)]
    assert ia.main(args) == 0
    with open(output, newline='', encoding='utf-8') as f:
        written = list(csv.DictReader(f))
    assert list(written[0]) == ia.COLUMNS
    assert any(r['neu'] == 'Wang Xinyu' and r['kandidat'] == 'Xinyu Wang' for r in written)
    before = output.read_bytes()
    with pytest.raises(SystemExit):
        ia.main(args)
    assert output.read_bytes() == before
    assert 'wta:' in capsys.readouterr().out


def test_cli_rejects_bad_cutoff(tmp_path):
    with pytest.raises(SystemExit):
        ia.main(['--matches', str(tmp_path / 'm.csv'), '--cutoff', '2026-06-01', '--output', str(tmp_path / 'o.csv')])


def test_compare_years_stops_at_same_day_in_each_year():
    rows = [row('Lara Doe', 'May Kay', '20260501')] * 49
    rows += [row('Lara Doe', 'Ada May', '20260612'), row('Lara Doe', 'Ada May', '20261116')]
    rows += [row('Ada May', 'May Kay', '20260701')] * 3
    lines = list(ia.compare_years(ia.collect(rows), 2026))
    assert len(lines) == 3
    assert 'neu 1, davon ≥5 Spiele 0' in lines[-1]
    assert lines[-1].endswith('(≥50 Spiele) 1')
