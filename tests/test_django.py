"""Django-Seiten mit gemocktem Scraper (keine Live-Requests an die Buchmacher)."""
import django
import pytest
from django.conf import settings

django.setup()

from django.test import Client  # noqa: E402
from django.test.utils import setup_test_environment  # noqa: E402

# Sonst ist response.context leer
setup_test_environment()

from predictor import views as predictor_views  # noqa: E402
from scraper import views  # noqa: E402
from src.predict import Prediction  # noqa: E402
from tests._fakes import FakePredictor  # noqa: E402


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(settings, "ALLOWED_HOSTS", ["testserver"])
    return Client()


@pytest.fixture
def tennis_scrape(monkeypatch):
    """Ein Tabilo-Match bei tipico als Scraper-Ergebnis, Predictor mit p = 0.6 für Spieler A."""
    events = [(["Tabilo, A.", "Carreno-Busta, P."], [2.00, 1.90], "tipico")]
    monkeypatch.setattr(views, "scrape_all_sites", lambda sites, n_outcomes: events)
    fake = FakePredictor(p=0.6)
    monkeypatch.setattr(views, "get_predictor", lambda: fake)
    return fake


def test_tennis_page_shows_value_bets(client, tennis_scrape):
    r = client.get("/scraper/tennis/?surface=Clay&min_ev=1.1")

    assert r.status_code == 200
    assert r.context['surface'] == "Clay"
    assert r.context['error'] is None
    # 0.6 * 2.00 = 1.2 > 1.1
    assert [side['name'] for _, side, *_ in r.context['bets']] == ["Tabilo, A."]


def test_tennis_page_auto_surface(client, tennis_scrape):
    r = client.get("/scraper/tennis/")
    assert r.context['surface'] == "Auto"
    # None = der Predictor bestimmt den Untergrund selbst
    assert tennis_scrape.surfaces == [None]


def test_tennis_page_without_model_still_shows_odds(client, monkeypatch):
    events = [(["Bu, Y.", "Ruud, C."], [1.85, 1.85], "bwin")]
    monkeypatch.setattr(views, "scrape_all_sites", lambda sites, n_outcomes: events)

    def no_model():
        raise FileNotFoundError("kein Modell")
    monkeypatch.setattr(views, "get_predictor", no_model)

    r = client.get("/scraper/tennis/?surface=Rasen&min_ev=abc")

    assert r.status_code == 200
    # unbekannter Untergrund -> automatisch
    assert r.context['surface'] == "Auto"
    assert r.context['min_ev'] == 1.05
    assert "kein Modell" in r.context['error']
    assert len(r.context['matches']) == 1


class FakeMatchPredictor:
    players = {("medvedev", "d"): "Medvedev D.", ("struff", "j"): "Struff J.L."}

    def __init__(self):
        self.calls = []

    class last_match_date:
        @staticmethod
        def date():
            return __import__("datetime").date(2026, 10, 6)

    tours = {"Medvedev D.": "atp", "Struff J.L.": "atp"}

    def resolve(self, name):
        from src.names import player_key
        return self.players.get(player_key(name))

    def resolve_pair(self, a, b, tour=None):
        return self.resolve(a), self.resolve(b)

    def shared_tour(self, a, b):
        return self.tours.get(a) if self.tours.get(a) == self.tours.get(b) else None

    def search(self, query, n=8):
        return ["Struff J.L."]

    def predict(self, a, b, surface=None, match_date=None, tournament=None, tour=None):
        self.calls.append((surface, tournament))
        self.tour_calls = getattr(self, 'tour_calls', []) + [tour]
        if surface is None:
            return Prediction(a, b, 0.75, 0.25, 30, 3, [f"{b}: nur 3 Matches in der Historie"], 'Clay', 'tournament')
        return Prediction(a, b, 0.75, 0.25, 30, 3, [f"{b}: nur 3 Matches in der Historie"], surface, 'manual')

    def h2h_record(self, a, b):
        return (2, 1)

    def player_info(self, name, surface=None, n_last=10):
        return {'name': name, 'rank': 5, 'elo': 2000, 'n_matches': 30, 'last': [],
                'last_wins': 0, 'surface_wins': 0, 'surface_matches': 0}


@pytest.fixture
def match_predictor(monkeypatch):
    """FakeMatchPredictor als get_predictor der Vorhersage-Seite; dieselbe Instanz kommt zurück."""
    fake = FakeMatchPredictor()
    monkeypatch.setattr(predictor_views, "get_predictor", lambda: fake)
    return fake


def test_predict_page_empty_form(client, match_predictor):
    r = client.get("/predict/")
    assert r.status_code == 200
    assert r.context['result'] is None
    assert r.context['players'] == ["Medvedev D.", "Struff J.L."]


def test_predict_page_shows_prediction(client, match_predictor):
    r = client.get("/?a=D.+Medvedev+RUS&b=Struff%2C+J.&surface=Clay&date=2026-10-12")

    assert r.status_code == 200
    res = r.context['result']
    assert (res['pct_a'], res['pct_b']) == (75.0, 25.0)
    assert res['fair_a'] == 1 / 0.75
    assert res['h2h'] == (2, 1)
    html = r.content.decode()
    assert "Medvedev D." in html and "12.10.2026" in html and "nur 3 Matches" in html
    # aufgelöste Namen gehen mit ihrer gemeinsamen Tour an predict, damit sie nicht erneut anders aufgelöst werden (#124)
    assert match_predictor.tour_calls == ["atp"]


def test_predict_page_auto_surface_from_tournament(client, match_predictor):
    r = client.get("/?a=Medvedev+D.&b=Struff+J.L.&t=Internazionali+BNL+d%27Italia")

    assert r.context['surface'] == "Auto"
    assert match_predictor.calls == [(None, "Internazionali BNL d'Italia")]
    assert "Clay (aus Turnier)" in r.content.decode()


def test_predict_page_unknown_player_suggests(client, match_predictor):
    r = client.get("/?a=Strufff&b=Medvedev+D.")

    assert r.context['result'] is None
    assert r.context['errors'] == [{'name': "Strufff", 'suggestions': ["Struff J.L."]}]


def test_predict_page_same_player(client, match_predictor):
    r = client.get("/?a=Medvedev+D.&b=D.+Medvedev")
    assert r.context['result'] is None
    assert r.context['errors'][0]['same'] is True


def test_predict_page_without_model(client, monkeypatch):
    def no_model():
        raise FileNotFoundError("kein Modell")
    monkeypatch.setattr(predictor_views, "get_predictor", no_model)

    r = client.get("/?a=Medvedev+D.&b=Struff+J.L.&date=kaputt")

    assert r.status_code == 200
    assert "kein Modell" in r.context['model_error']
    assert "python -m src.models.gbdt" in r.content.decode()


@pytest.mark.parametrize("url, label", [
    # Paper-Trading liegt seit #94 auf dem Tag betting-frozen
    pytest.param("/scraper/paper/", "Paper-Trading", id="paper-94"),
    # Die Fußball-Ansicht ist seit #92 entfernt
    pytest.param("/scraper/scrape-odds/", "Fußball", id="soccer-92"),
])
def test_removed_page_is_gone(client, match_predictor, url, label):
    """Entfernte Seiten: keine Seite, kein Link in der Navigation."""
    assert client.get(url).status_code == 404
    html = client.get("/").content.decode()
    assert label not in html and url not in html


def test_center_is_read_only_on_load(client, monkeypatch):
    def forbidden():
        pytest.fail('Opening the match center must not build the LightGBM predictor')

    monkeypatch.setattr(predictor_views, 'get_predictor', forbidden)
    assert 'Match center' in client.get('/').content.decode()


def test_matchup_json(client, match_predictor):
    data = client.get('/api/matchup/', {'a': 'Medvedev D.', 'b': 'Struff J.L.', 'surface': 'Hard'}).json()
    assert data['p'] == .75 and data['h2h'] == [2, 1]
    assert data['surface'] == 'Hard'


def test_dashboard_start_leaves_data_unchanged(client, tmp_path, monkeypatch):
    """Veraltete Daten: Das Dashboard lädt sie, aktualisiert sie aber nicht und schreibt auch keinen Cache (#102)."""
    import os
    from datetime import date
    from data_processing import predictor as dashboard_predictor
    from src import cache, data_loader, predict, update_data
    from tests.test_predict import fake_matches

    data = tmp_path / 'data'
    data.mkdir()
    path = data / 'matches.csv'
    fake_matches().to_csv(path, index=False)
    state = data / 'update_state.json'
    state.write_text('{"updated": "2025-12-01T00:00:00"}', encoding='utf-8')
    for f in (path, state):
        os.utime(f, (0, 0))
    monkeypatch.setattr(data_loader, 'MATCHES_PATH', str(path))
    monkeypatch.setattr(update_data, 'MATCHES_PATH', str(path))
    monkeypatch.setattr(update_data, 'STATE_PATH', str(state))
    monkeypatch.setattr(cache, 'CACHE_DIR', str(data / 'cache'))
    monkeypatch.setattr(predict.default_config, 'live_model', 'elo2')
    monkeypatch.setattr(dashboard_predictor, '_cached', None)
    updates = []  # nur mitschreiben: refresh_matches fängt Ausnahmen aus update ab
    monkeypatch.setattr(update_data, 'update', lambda *a, **k: updates.append(a))
    assert update_data.is_stale()

    def snapshot():
        return {p.relative_to(data): (p.stat().st_mtime_ns, p.read_bytes()) for p in data.rglob('*') if p.is_file()}

    before = snapshot()
    r = client.get('/predict/')

    assert r.status_code == 200 and 'model_error' not in r.context
    assert r.context['data_age'] == (date.today() - r.context['data_until']).days > 1
    assert f"{r.context['data_age']} Tage alt" in r.content.decode()
    assert updates == []
    assert snapshot() == before


@pytest.mark.parametrize('days, label', [(-1, 'heute'), (0, 'heute'), (1, '1 Tag alt'), (30, '30 Tage alt')])
def test_predict_page_shows_data_age(client, match_predictor, days, label):
    from datetime import datetime, timedelta

    match_predictor.last_match_date = datetime.now() - timedelta(days=days)
    html = client.get('/predict/').content.decode()
    assert f'({label})' in html and 'python -m src.update_data' in html


def test_rolling_archive_read_only(tmp_path, monkeypatch):
    from datetime import date
    import csv
    from predictor.archive import archive, COLUMNS

    monkeypatch.setattr(settings, 'REPO_ROOT', tmp_path)
    assert not archive(date(2026, 12, 19))[0]
    directory = tmp_path / 'data'
    directory.mkdir()
    path = directory / 'matches.csv'
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        for day, status in [('20251219', 'completed'), ('20251220', 'completed'),
                            ('20261219', 'W/O'), ('20261220', 'completed')]:
            writer.writerow(dict(match_date=day, tourney_date=day, status=status,
                                 tour='atp', winner_name='A', loser_name='B', surface='Hard',
                                 PSW='1.5', PSL='3', score='6-2 6-4'))
    stamp = path.stat().st_mtime_ns
    results, ratings, *_ = archive(date(2026, 12, 19))
    assert [r['date'] for r in results] == ['2026-12-19', '2025-12-20']
    assert results[0]['p'] is None
    assert .5 < results[1]['p'] < ratings.prob('atp', 'A', 'B', 'Hard')
    assert ratings.n['atp', 'A'] == 2
    assert results[1]['market'] == [0.66667, 'Pinnacle']
    assert path.stat().st_mtime_ns == stamp


def test_schedule_scores_ordered_by_winner(monkeypatch):
    from predictor import schedule

    data = {'live_datas': [{'milestone_id': 'm', 'details': {
        'competitor1_id': 'a', 'competitor2_id': 'b',
        'competitor1_round_scores': [{'score': 4}, {'score': 3}],
        'competitor2_round_scores': [{'score': 6}, {'score': 6}],
    }}]}
    monkeypatch.setattr(schedule, 'fetch', lambda *a, **kw: data)
    row = dict(id='m', competitor='b', status='Final')
    schedule.add_scores([row])
    assert row['score'] == '6-4 6-3'


def test_offline_schedule(client, monkeypatch, tmp_path):
    from predictor import center
    monkeypatch.setattr(settings, 'REPO_ROOT', tmp_path)
    monkeypatch.setattr(center, 'schedule', lambda _: ([], 12))
    assert client.get('/api/schedule/').json() == {'matches': [], 'failed': 12}


@pytest.mark.parametrize('content', ['empty', 'header', 'outside'])
def test_empty_archive(tmp_path, monkeypatch, content):
    import csv
    from datetime import date
    from predictor.archive import archive, COLUMNS

    monkeypatch.setattr(settings, 'REPO_ROOT', tmp_path)
    path = tmp_path / 'data' / 'matches.csv'
    path.parent.mkdir()
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        if content != 'empty':
            writer.writeheader()
        if content == 'outside':
            writer.writerow(dict(match_date='20180101', winner_name='A', loser_name='B'))

    results, ratings, players, courts, source = archive(date(2026, 12, 20))
    assert source == path.name
    assert not results and not players and not courts and not ratings.overall
