"""
Smoke-Test für MatchPredictor mit synthetischen Matchdaten (Schema von data/matches.csv). Prüft, dass die Pipeline
(Stand aufbauen -> Modell) durchläuft und konsistente Werte liefert.
"""
import os
import random

import pandas as pd
import pytest

from src.predict import MatchPredictor

PLAYERS = ["Daniil Medvedev", "Jan-Lennard Struff", "Jiri Lehecka", "Nuno Borges",
           "Pablo Carreno Busta", "Juan Manuel Cerundolo"]


def fake_matches(years=(2024, 2025), with_stats_until=2024):
    rng = random.Random(0)
    rows = []
    for year in years:
        for i in range(40):
            w, l = rng.sample(PLAYERS, 2)
            stats = {}
            if year <= with_stats_until:
                stats = {'w_ace': 8, 'w_df': 2, 'w_svpt': 70, 'w_1stIn': 45, 'w_1stWon': 35, 'w_2ndWon': 14,
                         'w_SvGms': 10, 'w_bpSaved': 3, 'w_bpFaced': 4, 'l_ace': 4, 'l_df': 3, 'l_svpt': 72,
                         'l_1stIn': 40, 'l_1stWon': 28, 'l_2ndWon': 12, 'l_SvGms': 10, 'l_bpSaved': 4, 'l_bpFaced': 7}
            rows.append({
                'tourney_name': rng.choice(['Shanghai Masters', 'Roland Garros', 'Wimbledon']),
                'winner_name': w, 'loser_name': l,
                'winner_rank': rng.randint(1, 150), 'loser_rank': rng.randint(1, 150),
                'surface': rng.choice(['Hard', 'Clay', 'Grass']),
                'tourney_date': f"{year}{1 + i // 4:02d}{1 + i % 28:02d}",
                'match_date': f"{year}{1 + i // 4:02d}{1 + i % 28:02d}",
                'match_num': i, 'round': 'R32', 'score': '6-4 6-7(1) 7-5',
                'status': 'completed', 'B365W': 1.5, 'B365L': 2.5, **stats,
            })
    # Ein Walkover: darf weder in die Historie noch ins H2H
    rows.append({**rows[-1], 'match_num': 999, 'score': 'W/O', 'status': 'W/O',
                 'winner_name': PLAYERS[0], 'loser_name': PLAYERS[1]})
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def predictor():
    return MatchPredictor(matches=fake_matches(), model="elo2")


def test_history_built(predictor):
    assert set(predictor.matches) == set(PLAYERS)
    # 80 gespielte Matches, der Walkover zählt nicht
    assert sum(len(h) for h in predictor.matches.values()) == 2 * 80


def test_has_stats_flag(predictor):
    hist = predictor.matches["Daniil Medvedev"]
    with_stats = [m['has_stats'] for m in hist if m['date'].year == 2024]
    without = [m['has_stats'] for m in hist if m['date'].year == 2025]
    assert with_stats and set(with_stats) == {True}
    assert without and set(without) == {False}


@pytest.mark.parametrize("name, expected", [
    ("D. Medvedev RUS", "Daniil Medvedev"),
    ("Medvedev D.", "Daniil Medvedev"),
    ("Carreno-Busta, P.", "Pablo Carreno Busta"),
    ("Struff J.L.", "Jan-Lennard Struff"),
    ("Cerundolo, J. M.", "Juan Manuel Cerundolo"),
    ("Cerundolo J.M.", "Juan Manuel Cerundolo"),
    ("Daniil Medvedev", "Daniil Medvedev"),
    ("Sramkova, R.", None),
])
def test_resolves_names(predictor, name, expected):
    assert predictor.resolve(name) == expected


def test_prediction_is_valid_and_symmetric(predictor):
    ab = predictor.predict("D. Medvedev RUS", "J.-L. Struff GER", surface="Hard")
    ba = predictor.predict("J.-L. Struff GER", "D. Medvedev RUS", surface="Hard")

    assert 0.0 < ab.prob_a < 1.0
    assert ab.prob_a + ab.prob_b == pytest.approx(1.0)
    # Ergebnis unabhängig von der Reihenfolge
    assert ab.prob_a == pytest.approx(ba.prob_b, abs=1e-6)


def test_unknown_player_gives_none(predictor):
    assert predictor.predict("Daniil Medvedev", "Unbekannt X.") is None
    assert predictor.predict("Daniil Medvedev", "Medvedev D.") is None


def test_player_info(predictor):
    info = predictor.player_info("Daniil Medvedev", surface="Hard", n_last=5)

    assert info['name'] == "Daniil Medvedev"
    assert info['n_matches'] == len(predictor.matches["Daniil Medvedev"])
    assert len(info['last']) == 5
    # neuestes Match zuerst
    assert info['last'][0]['date'] >= info['last'][-1]['date']
    assert info['last_wins'] == sum(m['won'] for m in info['last'])
    assert 0 <= info['surface_wins'] <= info['surface_matches']
    assert isinstance(info['elo'], int)
    assert info['last'][0]['tournament'] in ('Shanghai Masters', 'Roland Garros', 'Wimbledon')
    # Ergebnis aus Sicht des Spielers
    for m in info['last']:
        assert m['score'] == ('6-4 6-7(1) 7-5' if m['won'] else '4-6 7-6(1) 5-7')


def test_h2h_record_is_consistent(predictor):
    a, b = "Daniil Medvedev", "Jan-Lennard Struff"
    wins_a, wins_b = predictor.h2h_record(a, b)
    assert predictor.h2h_record(b, a) == (wins_b, wins_a)

    played = [m for m in predictor.matches[a] if m['opponent'] == b]
    assert wins_a == sum(m['won'] for m in played)
    assert wins_a + wins_b == len(played)
    assert predictor.h2h_record(a, "Unbekannt X.") == (0, 0)


def test_search(predictor):
    assert predictor.search("medv")[0] == "Daniil Medvedev"
    assert "Jan-Lennard Struff" in predictor.search("Jan-Lennard Strufff")


def test_surface_lookup_from_tournament(predictor):
    # Turniernamen aus den Daten: Wimbledon/Roland Garros/Shanghai mit dem Untergrund des neuesten Eintrags
    surface, source = predictor.surface_for("Wimbledon")
    assert source == 'tournament' and surface in ('Hard', 'Clay', 'Grass')
    expected = [m['surface'] for ms in predictor.matches.values() for m in ms if m['tournament'] == 'Wimbledon']
    assert surface in expected


def test_surface_auto_and_override(predictor):
    pred = predictor.predict("Daniil Medvedev", "Jan-Lennard Struff", tournament="Rolex Shanghai Masters")
    assert pred.surface_source == 'tournament'
    manual = predictor.predict("Daniil Medvedev", "Jan-Lennard Struff", surface="Clay", tournament="Shanghai Masters")
    assert (manual.surface, manual.surface_source) == ("Clay", "manual")
    # Unbekanntes Turnier, kein laufendes Turnier (Daten enden 2025): Standard
    unknown = predictor.predict("Daniil Medvedev", "Jan-Lennard Struff", tournament="Nirgendwo Open",
                                match_date="2026-10-01")
    assert (unknown.surface, unknown.surface_source) == ("Hard", "default")


def test_surface_from_current_tournament(predictor):
    last = max(m['date'] for m in predictor.matches["Daniil Medvedev"])
    surface, source = predictor.surface_for(None, ("Daniil Medvedev",), match_date=last)
    assert source == 'current'
    assert surface == predictor.matches["Daniil Medvedev"][-1]['surface']


def test_predict_proba_interface(predictor):
    p = predictor.predict_proba({'player_a': "Daniil Medvedev", 'player_b': "Jan-Lennard Struff", 'surface': "Hard"})
    q = predictor.predict_proba({'player_a': "Jan-Lennard Struff", 'player_b': "Daniil Medvedev", 'surface': "Hard"})
    assert 0 < p < 1 and p == pytest.approx(1 - q, abs=1e-6)
    assert predictor.predict_proba({'player_a': "Daniil Medvedev", 'player_b': "Unbekannt X."}) is None


def test_live_model_elo2(predictor):
    pred = predictor
    out = pred.predict("Daniil Medvedev", "Jan-Lennard Struff", surface="Clay")
    assert out.model == 'elo2'
    tour = pred.tour["Daniil Medvedev"]
    assert out.prob_a == pytest.approx(pred.elo2.prob(tour, "Daniil Medvedev", "Jan-Lennard Struff", "Clay"))
    assert out.prob_a + pred.predict("Jan-Lennard Struff", "Daniil Medvedev", surface="Clay").prob_a == pytest.approx(1)
    with pytest.raises(ValueError):
        MatchPredictor(matches=fake_matches(), model='xgboost')


LIVE_YEARS = (2022, 2023, 2024, 2025)


# Erstes Jahr von fake_matches(): Vorgeschichte der Live-Modelle in den Tests (GBDTModel.history)
TEST_HISTORY = 2024


@pytest.fixture(scope="module")
def live_gbdt_dir(tmp_path_factory):
    """Ordner mit einem einmal trainierten gbdt_atp.pkl (nur gelesen; MatchPredictor schreibt nicht hinein)."""
    pytest.importorskip('lightgbm')
    from src.evaluation.predictors import prepare_matches
    from src.models.gbdt import GBDTParams, train_live

    folder = tmp_path_factory.mktemp("gbdt")
    train_live(prepare_matches(fake_matches(years=LIVE_YEARS)), params=GBDTParams(max_rounds=30, min_data_in_leaf=5),
               val_months=6, history=TEST_HISTORY).save(str(folder / "gbdt_atp.pkl"))
    return str(folder)


def test_live_model_gbdt(tmp_path, live_gbdt_dir):
    df = fake_matches(years=LIVE_YEARS)
    with pytest.raises(FileNotFoundError):
        MatchPredictor(matches=df, model='gbdt', gbdt_dir=str(tmp_path / "leer"))
    pred = MatchPredictor(matches=df, model='gbdt', gbdt_dir=live_gbdt_dir)
    p = pred.predict_proba({'player_a': "Daniil Medvedev", 'player_b': "Nuno Borges", 'surface': "Hard",
                            'date': "2026-01-10"})
    q = pred.predict_proba({'player_a': "Nuno Borges", 'player_b': "Daniil Medvedev", 'surface': "Hard",
                            'date': "2026-01-10"})
    assert 0 < p < 1 and p == pytest.approx(1 - q, abs=1e-9)


def test_live_gbdt_unknown_rank_like_training(live_gbdt_dir, monkeypatch):
    """Spieler ohne Rang: live wie im Training MISSING_RANK, nicht 0 (-> NaN, das LightGBM wie Rang 0 behandelt).
    Die Live-Zeile baut MatchPredictor aus seinen eigenen Matches, das geladene Modell spielt dafür keine Rolle."""
    import math

    from src.evaluation.predictors import MISSING_RANK

    df = fake_matches(years=LIVE_YEARS)
    df.loc[df['winner_name'] == "Nuno Borges", 'winner_rank'] = None
    df.loc[df['loser_name'] == "Nuno Borges", 'loser_rank'] = None
    pred = MatchPredictor(matches=df, model='gbdt', gbdt_dir=live_gbdt_dir)
    rows = []
    model = pred.gbdt['atp']
    monkeypatch.setattr(model, 'predict', lambda row, f=model.predict: rows.append(row) or f(row))
    pred.predict_proba({'player_a': "Daniil Medvedev", 'player_b': "Nuno Borges", 'surface': "Hard",
                        'date': "2026-01-10"})
    row = rows[0].iloc[0]
    assert row['log_rank_b'] == pytest.approx(math.log(MISSING_RANK + 1))
    assert math.isfinite(row['log_rank_diff'])


def test_records_same_values_as_iterrows():
    """records liefert dieselben Python-Werte wie iterrows, gleiche Texte und Daten sind dabei ein Objekt."""
    from src.data_loader import records
    df = pd.DataFrame({'text': ['a', None, 'a'], 'num': [1.5, float('nan'), 3.0], 'n': [1, 2, 3],
                       'day': pd.to_datetime(['2026-01-01', '2026-01-01', None])})
    df['text'] = df['text'].astype('str')
    columns = ['text', 'num', 'n', 'day', 'fehlt']
    rows = list(records(df, columns))
    for row, (_, full) in zip(rows, df.iterrows()):
        assert set(row) == set(df.columns)
        for c in df.columns:
            a, b = row[c], full[c]
            assert type(a) is type(b) and (a == b or (a != a and b != b))
    assert rows[0]['text'] is rows[2]['text'] and rows[0]['day'] is rows[1]['day']
    assert list(records(df, ['fehlt'])) == [{}, {}, {}]


def _feature_state(builder):
    """FeatureBuilder-Stand ohne leere Einträge (row() legt für Abfragen leere Defaults an)."""
    players = {k: (list(s.recent), {sf: list(d) for sf, d in s.surface.items() if d}, list(s.days), s.n, s.last_date,
                   s.last_retired) for k, s in builder.players.items() if s.n}
    return players, {k: v for k, v in builder.h2h.items() if v}


def test_live_gbdt_state_like_feature_table(live_gbdt_dir):
    """Der Feature-Stand aus dem einen Durchlauf von _build_history ist der von feature_table(prepare_matches(...))."""
    from src.evaluation.predictors import prepare_matches
    from src.features import FeatureBuilder, feature_table

    df = fake_matches(years=LIVE_YEARS)
    df.loc[3, ['status', 'score']] = ['RET', '6-4 2-1 RET']
    pred = MatchPredictor(matches=df, model='gbdt', gbdt_dir=live_gbdt_dir)
    ref = FeatureBuilder()
    feature_table(prepare_matches(df), ref)
    assert _feature_state(pred.features) == _feature_state(ref)


@pytest.fixture
def matches_csv(tmp_path, monkeypatch):
    """
    Standard-Datenpfad auf eine eigene matches.csv, Cache in tmp_path/cache, kein Daten-Update. Die Historie des
    Live-Stands (DEFAULT_HISTORY) beginnt mit dem ersten Jahr der erfundenen Daten, ohne lange Historie davor.
    """
    from src import cache, data_loader, feature_groups, update_data
    path = tmp_path / "matches.csv"
    fake_matches().to_csv(path, index=False)
    monkeypatch.setattr(feature_groups, 'DEFAULT_HISTORY', {'atp': TEST_HISTORY, 'wta': TEST_HISTORY})
    monkeypatch.setattr(update_data, 'FIRST_YEAR', TEST_HISTORY)
    monkeypatch.setattr(data_loader, 'MATCHES_PATH', str(path))
    monkeypatch.setattr(update_data, 'is_stale', lambda *a, **k: False)
    monkeypatch.setattr(cache, 'CACHE_DIR', str(tmp_path / "cache"))
    return path


@pytest.mark.parametrize("model", ['elo2', 'gbdt'])
def test_state_cache_until_matches_change(matches_csv, tmp_path, monkeypatch, request, model):
    """Zweiter Aufbau kommt aus data/cache (gleiche Vorhersagen), eine neue matches.csv baut neu."""
    kwargs = {'gbdt_dir': request.getfixturevalue('live_gbdt_dir')} if model == 'gbdt' else {}
    built = []
    build = MatchPredictor._build_history
    monkeypatch.setattr(MatchPredictor, '_build_history', lambda self, df: built.append(len(df)) or build(self, df))
    match = {'player_a': "Daniil Medvedev", 'player_b': "Nuno Borges", 'surface': "Clay", 'date': "2026-01-10"}

    first = MatchPredictor(model=model, **kwargs)
    assert (tmp_path / "cache" / f"predictor_{model}.pkl").exists() and len(built) == 1
    second = MatchPredictor(model=model, **kwargs)
    assert len(built) == 1  # aus dem Cache
    assert second.predict_proba(match) == first.predict_proba(match)
    assert second.player_info("Daniil Medvedev", "Clay") == first.player_info("Daniil Medvedev", "Clay")
    assert second.surface_for("Wimbledon") == first.surface_for("Wimbledon")
    assert MatchPredictor(model=model, use_cache=False, **kwargs).predict_proba(match) == first.predict_proba(match)
    assert len(built) == 2

    df = fake_matches()
    df = pd.concat([df, df.iloc[[0]].assign(match_num=1000, winner_name="Nuno Borges", loser_name="Daniil Medvedev")])
    df.to_csv(matches_csv, index=False)
    third = MatchPredictor(model=model, **kwargs)
    assert len(built) == 3 and third.h2h_record("Nuno Borges", "Daniil Medvedev") != first.h2h_record(
        "Nuno Borges", "Daniil Medvedev")


# ------------------------------------------------------------ Feature-Gruppen live (#47)

TOUR_PLAYERS = {'atp': [f"Atp Spieler{i}" for i in range(8)], 'wta': [f"Wta Spielerin{i}" for i in range(8)]}
SCORES = ['6-4 6-7(1) 7-5', '6-3 6-2', '7-6(5) 3-6 6-1', '6-1 2-0 RET', '6-4 3-6 7-6(8) 4-6 6-2']


def _stats(rng):
    out = {}
    for side in ('w', 'l'):
        svpt = rng.randint(50, 90)
        first_in = rng.randint(svpt // 2, svpt - 5)
        faced = rng.randint(0, 10)
        out.update({f'{side}_svpt': svpt, f'{side}_1stIn': first_in, f'{side}_1stWon': rng.randint(20, first_in),
                    f'{side}_2ndWon': rng.randint(5, svpt - first_in), f'{side}_ace': rng.randint(0, 15),
                    f'{side}_df': rng.randint(0, 8), f'{side}_bpFaced': faced, f'{side}_bpSaved': rng.randint(0, faced)})
    return out


def _player_meta(name):
    i = int(name[-1])
    return {'rank': 10 * i + 3, 'hand': 'L' if i % 3 == 0 else 'R', 'dob': f"19{90 + i}0{1 + i % 9}15",
            'ioc': ['GER', 'ESP', 'USA'][i % 3]}


def group_matches(tours=('atp', 'wta'), n=160, seed=1):
    """
    Erfundene Matches beider Touren mit allem, was die Feature-Gruppen lesen: Aufschlag-Stats (nicht bei jedem Match),
    verschiedene Spielstände inkl. Aufgabe, Best-of-5 (ATP-Slams), ein Walkover. Rang, Hand, Geburtstag und Land sind
    je Spieler fest, damit die Live-Zeile (letzter Stand) und die Backtest-Zeile (Werte des Matches) gleich sein können.
    """
    rng = random.Random(seed)
    rows = []
    start = pd.Timestamp('2023-01-02')
    for tour in tours:
        for i in range(n):
            w, l = rng.sample(TOUR_PLAYERS[tour], 2)
            mw, ml = _player_meta(w), _player_meta(l)
            slam = tour == 'atp' and i % 7 == 0
            day = (start + pd.Timedelta(days=4 * i)).strftime('%Y%m%d')
            score = SCORES[4] if slam else rng.choice(SCORES[:4])
            rows.append({
                'tour': tour, 'tourney_name': 'Wimbledon' if slam else rng.choice(['Halle Open', 'Rome Open']),
                'tourney_date': day, 'match_date': day, 'match_num': i, 'round': 'R32',
                'winner_name': w, 'loser_name': l, 'winner_rank': mw['rank'], 'loser_rank': ml['rank'],
                **{f'winner_{k}': mw[k] for k in ('hand', 'dob', 'ioc')},
                **{f'loser_{k}': ml[k] for k in ('hand', 'dob', 'ioc')},
                'surface': rng.choice(['Hard', 'Clay', 'Grass']), 'best_of': 5 if slam else 3, 'score': score,
                'status': 'RET' if 'RET' in score else 'completed',
                **(_stats(rng) if rng.random() < 0.7 else {}),
            })
        # Ein Walkover: zählt weder im Backtest noch live
        rows.append({**rows[-1], 'match_num': 999, 'score': 'W/O', 'status': 'W/O'})
    return pd.DataFrame(rows)


def _next_match(tour, a, b, history):
    """Ein Match nach dem Ende der Historie (A gewinnt), mit den festen Spielerwerten."""
    day = (pd.to_datetime(history['match_date']).max() + pd.Timedelta(days=9)).strftime('%Y%m%d')
    ma, mb = _player_meta(a), _player_meta(b)
    best_of = 5 if tour == 'atp' else 3
    return {'tour': tour, 'tourney_name': 'Final Open', 'tourney_date': day, 'match_date': day, 'match_num': 0,
            'round': 'F', 'winner_name': a, 'loser_name': b, 'winner_rank': ma['rank'], 'loser_rank': mb['rank'],
            **{f'winner_{k}': ma[k] for k in ('hand', 'dob', 'ioc')},
            **{f'loser_{k}': mb[k] for k in ('hand', 'dob', 'ioc')},
            'surface': 'Clay', 'best_of': best_of, 'score': '6-4 6-4', 'status': 'completed'}


@pytest.fixture(scope="module")
def group_gbdt_dir(tmp_path_factory):
    """gbdt_atp.pkl und gbdt_wta.pkl mit den Standardgruppen der Tour (train_live wie python -m src.models.gbdt)."""
    pytest.importorskip('lightgbm')
    from src.evaluation.predictors import prepare_matches
    from src.models.gbdt import GBDTParams, train_live

    folder = tmp_path_factory.mktemp("gbdt_groups")
    df = group_matches()
    for tour in ('atp', 'wta'):
        train_live(prepare_matches(df[df['tour'] == tour]), params=GBDTParams(max_rounds=20, min_data_in_leaf=5),
                   val_months=6).save(str(folder / f"gbdt_{tour}.pkl"))
    return str(folder)


@pytest.mark.parametrize("tour", ['atp', 'wta'])
def test_live_row_like_gbdt_table(group_gbdt_dir, monkeypatch, tour):
    """
    Train/Serve-Parität (#47): Die Zeile, die MatchPredictor dem Live-Modell gibt, ist für das nächste Match die Zeile,
    die gbdt_table im Backtest für dieses Match baut, über alle Spalten des Standard-gbdt (FEATURES + Gruppen der Tour).
    """
    from src.evaluation.predictors import prepare_matches
    from src.feature_groups import default_groups, group_columns
    from src.models.gbdt import FEATURES, gbdt_table

    df = group_matches()
    pred = MatchPredictor(matches=df, model='gbdt', gbdt_dir=group_gbdt_dir)
    model = pred.gbdt[tour]
    assert model.groups == default_groups(tour)
    assert model.features == FEATURES + group_columns(default_groups(tour))

    history = df[df['tour'] == tour]
    a, b = TOUR_PLAYERS[tour][1], TOUR_PLAYERS[tour][2]
    nxt = _next_match(tour, a, b, history)
    table = gbdt_table(prepare_matches(pd.concat([history, pd.DataFrame([nxt])], ignore_index=True)),
                       groups=default_groups(tour))
    ref = table[table['date'] == pd.Timestamp(nxt['match_date'])]
    assert len(ref) == 1
    ref = ref.iloc[0]

    rows = []
    monkeypatch.setattr(model, 'predict', lambda row, f=model.predict: rows.append(row) or f(row))
    pred.predict(ref['player_a'], ref['player_b'], surface=nxt['surface'], match_date=ref['date'],
                 best_of=nxt['best_of'], tournament=nxt['tourney_name'], rnd=nxt['round'])
    live = rows[0].iloc[0]

    group_cols = group_columns(default_groups(tour))
    if group_cols:  # ATP hat seit 19.12.2026 keine Standardgruppen
        assert live[group_cols].notna().any()  # die Gruppen sind live gefüllt, nicht nur NaN
    if 'serve' in default_groups(tour):
        assert live['stat_matches_a'] > 0 and live['stat_matches_b'] > 0
    expected = ref[model.features].to_numpy(float)
    got = live[model.features].to_numpy(float)
    diff = [c for c, x, y in zip(model.features, expected, got) if not (x == y or (x != x and y != y)
                                                                         or abs(x - y) <= 1e-12)]
    assert not diff, {c: (ref[c], live[c]) for c in diff}


def _edition_rows(tour, history):
    """
    Eine laufende Austragung nach dem Ende der Historie (mit tourney_id wie in den echten Daten): R32 A schlägt X und
    B schlägt Y, danach ein W/O, das A gegen Z abgibt (in einem anderen Turnier). Das nächste Match ist A gegen B
    in der R16 derselben Austragung.
    """
    a, b, x, y, z = (TOUR_PLAYERS[tour][i] for i in (1, 2, 3, 4, 5))
    start = pd.to_datetime(history['match_date']).max() + pd.Timedelta(days=9)
    day = [(start + pd.Timedelta(days=i)).strftime('%Y%m%d') for i in range(3)]
    base = {'tour': tour, 'tourney_name': 'Halle Open', 'tourney_id': f'{tour}-halle', 'tourney_level': 'A',
            'level': 'main', 'tourney_ioc': 'GER', 'tourney_date': day[0], 'surface': 'Grass', 'best_of': 3,
            'status': 'completed'}

    def row(w, l, d, **kw):
        mw, ml = _player_meta(w), _player_meta(l)
        return {**base, 'winner_name': w, 'loser_name': l, 'match_date': d, 'winner_rank': mw['rank'],
                'loser_rank': ml['rank'], **{f'winner_{k}': mw[k] for k in ('hand', 'dob', 'ioc')},
                **{f'loser_{k}': ml[k] for k in ('hand', 'dob', 'ioc')}, **kw}
    rng = random.Random(7)
    rows = [row(a, x, day[0], round='R32', match_num=1, score='6-4 6-4', **_stats(rng)),
            row(b, y, day[0], round='R32', match_num=2, score='7-6(3) 6-3', **_stats(rng)),
            row(z, a, day[1], round='R32', match_num=1, score='W/O', status='W/O', tourney_name='Other Cup',
                tourney_id=f'{tour}-other', tourney_date=day[1])]
    nxt = row(a, b, day[2], round='R16', match_num=3, score='6-3 6-4')
    return rows, nxt


@pytest.mark.parametrize("tour", ['atp', 'wta'])
def test_live_row_like_gbdt_table_same_edition(group_gbdt_dir, monkeypatch, tour):
    """
    Wie test_live_row_like_gbdt_table, aber mitten in einer Austragung (#68): Live kennt die Runde nicht und nimmt die
    nach dem letzten Sieg (NEXT_ROUND), das Turnier über den Namen (gleiche tourney_id, Turnierverlauf zählt), und
    das W/O steht im Stand von activity. Alle Spalten des Standard-gbdt gleich der Zeile aus gbdt_table.
    """
    from src.evaluation.predictors import prepare_matches
    from src.feature_groups import default_groups
    from src.models.gbdt import gbdt_table

    history = group_matches()
    rows, nxt = _edition_rows(tour, history[history['tour'] == tour])
    df = pd.concat([history, pd.DataFrame(rows)], ignore_index=True)
    pred = MatchPredictor(matches=df, model='gbdt', gbdt_dir=group_gbdt_dir)
    model = pred.gbdt[tour]

    own = df[df['tour'] == tour]
    table = gbdt_table(prepare_matches(pd.concat([own, pd.DataFrame([nxt])], ignore_index=True)),
                       groups=default_groups(tour))
    ref = table[table['date'] == pd.Timestamp(nxt['match_date'])]
    assert len(ref) == 1
    ref = ref.iloc[0]

    info = pred.tourney_for('Halle Open', (ref['player_a'], ref['player_b']), ref['date'])
    assert info['tourney_id'] == f'{tour}-halle' and info['round'] == 'R16' and info['level'] == 'main'

    seen = []
    monkeypatch.setattr(model, 'predict', lambda row, f=model.predict: seen.append(row) or f(row))
    pred.predict(ref['player_a'], ref['player_b'], surface='Grass', match_date=ref['date'], best_of=3,
                 tournament='Halle Open')
    live = seen[0].iloc[0]
    if 'context' in default_groups(tour):
        assert live['round_ord'] == ref['round_ord'] and live[['tm_matches_a', 'tm_matches_b']].max() == 1
    if 'activity' in default_groups(tour):
        a_col = 'a' if ref['player_a'] == TOUR_PLAYERS[tour][1] else 'b'
        assert live[f'wo_last_{a_col}'] == 1  # A hat das W/O abgegeben
    expected = ref[model.features].to_numpy(float)
    got = live[model.features].to_numpy(float)
    diff = [c for c, x, y in zip(model.features, expected, got) if not (x == y or (x != x and y != y)
                                                                         or abs(x - y) <= 1e-12)]
    assert not diff, {c: (ref[c], live[c]) for c in diff}


def _tm_row(tour, w, l, day, **kw):
    mw, ml = _player_meta(w), _player_meta(l)
    return {'tour': tour, 'tourney_date': day, 'match_date': day, 'surface': 'Clay', 'best_of': 3,
            'status': 'completed', 'score': '6-4 6-4', 'level': 'main', 'tourney_level': 'A', 'tourney_ioc': 'TUN',
            'winner_name': w, 'loser_name': l, 'winner_rank': mw['rank'], 'loser_rank': ml['rank'],
            **{f'winner_{k}': mw[k] for k in ('hand', 'dob', 'ioc')},
            **{f'loser_{k}': ml[k] for k in ('hand', 'dob', 'ioc')}, **kw}


def _edition_predictor(rows):
    history = group_matches(tours=('atp',))
    return MatchPredictor(matches=pd.concat([history, pd.DataFrame(rows)], ignore_index=True), model='elo2'), history


def _days(history, n):
    start = pd.to_datetime(history['match_date']).max() + pd.Timedelta(days=9)
    return [(start + pd.Timedelta(days=i)).strftime('%Y%m%d') for i in range(n)]


def test_tourney_for_weekly_edition_is_new():
    """
    Review #68: Ein wöchentliches Turnier mit gleichem Namen (M15 Monastir) ist in der Folgewoche eine neue
    Austragung, auch wenn die alte keine 10 Tage zurückliegt: Finale gespielt, oder ein Spieler hat dort verloren.
    """
    a, b, x = (TOUR_PLAYERS['atp'][i] for i in (1, 2, 3))
    history = group_matches(tours=('atp',))
    d = _days(history, 6)
    week1 = dict(tourney_name='M15 Monastir', tourney_id='m15-w1', level='itf', tourney_level='15')
    rows = [_tm_row('atp', a, x, d[0], round='SF', **week1), _tm_row('atp', a, b, d[1], round='F', **week1)]
    pred, _ = _edition_predictor(rows)
    info = pred.tourney_for('M15 Monastir', (a, b), pd.Timestamp(d[4]))
    assert info['tourney_id'] == 'live:M15 Monastir' and info['round'] == '' and info['level'] == 'itf'
    assert pred.tourney_for(None, (a, b), pd.Timestamp(d[4]))['tourney_id'] == ''  # Finale vorbei: kein laufendes

    # ohne Finale: B hat im Halbfinale verloren, also läuft die Austragung für A gegen B nicht mehr
    rows = [_tm_row('atp', a, x, d[0], round='QF', **week1), _tm_row('atp', x, b, d[1], round='SF', **week1)]
    pred, _ = _edition_predictor(rows)
    assert pred.tourney_for('M15 Monastir', (a, b), pd.Timestamp(d[3]))['tourney_id'] == 'live:M15 Monastir'


def test_tourney_for_round_and_fallbacks():
    """Review #68: nach Q2 keine erfundene Q3, Sponsorname fällt auf die laufende Austragung zurück, Level gilt."""
    a, b, x, y = (TOUR_PLAYERS['atp'][i] for i in (1, 2, 3, 4))
    history = group_matches(tours=('atp',))
    d = _days(history, 4)
    vienna = dict(tourney_name='Vienna', tourney_id='tml-vienna', tourney_ioc='AUT')
    rows = [_tm_row('atp', a, x, d[0], round='Q2', **vienna), _tm_row('atp', b, y, d[0], round='R32', **vienna)]
    pred, _ = _edition_predictor(rows)
    # A kommt aus der Q2, B aus der R32: die Runde ist offen (nicht Q3)
    assert pred.tourney_for('Vienna', (a, b), pd.Timestamp(d[1]))['round'] == ''
    # Sponsorname, den die Daten nicht kennen: die laufende Austragung der Spieler
    info = pred.tourney_for('Erste Bank Open', (a, b), pd.Timestamp(d[1]), rnd='R16')
    assert info['tourney_id'] == 'tml-vienna' and info['tourney_ioc'] == 'AUT' and info['round'] == 'R16'

    # Lyon: ATP 250 im Mai, Challenger im Juni, gleicher Schlüssel; das angegebene Level gilt
    lyon = [_tm_row('atp', x, y, d[0], round='F', tourney_name='Lyon Open', tourney_id='lyon-250'),
            _tm_row('atp', y, x, d[2], round='F', tourney_name='Lyon Challenger', tourney_id='lyon-ch', level='challenger',
                    tourney_level='C')]
    pred, _ = _edition_predictor(lyon)
    late = pd.Timestamp(d[2]) + pd.Timedelta(days=300)
    main = pred.tourney_for('Lyon Open', (a, b), late, level='main')
    assert main['level'] == 'main' and main['tourney_level'] == 'A' and main['tourney_name'] == 'Lyon Open'
    assert pred.tourney_for('Lyon Open', (a, b), late)['level'] == 'challenger'  # ohne Level: die jüngste
    unknown = pred.tourney_for('Nowhere Open', (a, b), late, level='itf')
    assert unknown['level'] == 'itf' and unknown['tourney_level'] == '' and unknown['tourney_id'] == 'live:Nowhere Open'


def test_load_state_long_history_per_tour(matches_csv, monkeypatch):
    """Review #68: Die lange Historie wird je Tour geladen (Namensabgleich je Tour wie im Training), elo2 ohne sie."""
    from src import data_loader
    from src import history as hist
    from src import update_data

    calls = []

    def load_long(first, last, tour, **kwargs):
        calls.append((first, tour))
        return data_loader.load_matches(first_year=first, refresh=False, tour=tour)
    # FIRST_YEAR nach dem ersten Datenjahr: die Historie ab TEST_HISTORY gilt als lange Historie
    monkeypatch.setattr(update_data, 'FIRST_YEAR', TEST_HISTORY + 1)
    monkeypatch.setattr(hist, 'load_long', load_long)
    monkeypatch.setattr(MatchPredictor, '_init_gbdt', lambda self, folder: None)
    MatchPredictor(model='gbdt', use_cache=False)
    assert calls == [(TEST_HISTORY, 'atp'), (TEST_HISTORY, 'wta')]
    calls.clear()
    MatchPredictor(model='elo2', use_cache=False)
    assert calls == []


def test_train_live_from_year():
    """train_from (#68): die Jahre davor sind nur Vorgeschichte, trainiert wird auf den Matches ab train_from."""
    pytest.importorskip('lightgbm')
    from src.evaluation.predictors import prepare_matches
    from src.models.gbdt import GBDTParams, train_live

    matches = prepare_matches(fake_matches(years=LIVE_YEARS))
    params = GBDTParams(max_rounds=10, min_data_in_leaf=5)
    full = train_live(matches, params=params, val_months=6)
    part = train_live(matches, params=params, val_months=6, train_from=2024, history=2022)
    assert part.history == 2022 and full.history is None
    assert 0 < part.n_rows < full.n_rows


def test_live_rejects_model_with_other_history(matches_csv, live_gbdt_dir, monkeypatch):
    """Ein Live-Modell mit anderer Vorgeschichte als der Live-Stand (DEFAULT_HISTORY, #68) wird abgelehnt."""
    from src.models.gbdt import GBDTModel

    model = GBDTModel.load(os.path.join(live_gbdt_dir, "gbdt_atp.pkl"))
    assert model.history == TEST_HISTORY
    monkeypatch.setattr(GBDTModel, 'load', classmethod(lambda cls, path: setattr(model, 'history', 2015) or model))
    with pytest.raises(ValueError, match="Vorgeschichte ab 2015"):
        MatchPredictor(model='gbdt', gbdt_dir=live_gbdt_dir, use_cache=False)


def test_live_rejects_model_with_other_gaps(live_gbdt_dir, monkeypatch, tmp_path):
    """Ein Live-Modell, das fehlende Spielstände anders behandelt als der Live-Stand (DEFAULT_GAPS, #42), wird abgelehnt."""
    from src import feature_groups
    from src.models.gbdt import GBDTModel

    model = GBDTModel.load(os.path.join(live_gbdt_dir, "gbdt_atp.pkl"))
    assert model.gaps == feature_groups.default_gaps('atp')
    model.gaps = 'nan' if model.gaps == 'half' else 'half'
    model.save(str(tmp_path / "gbdt_atp.pkl"))
    with pytest.raises(ValueError, match=f"gaps={model.gaps}"):
        MatchPredictor(matches=fake_matches(), model='gbdt', gbdt_dir=str(tmp_path))


def test_live_rejects_model_without_groups(tmp_path):
    """Ein Live-Modell ohne die Standardgruppen (trainiert vor #47) wird beim Laden abgelehnt, nicht still benutzt."""
    import pickle

    pytest.importorskip('lightgbm')
    from src.evaluation.predictors import prepare_matches
    from src.models.gbdt import FEATURES, GBDTParams, train_live

    df = group_matches(tours=('wta',))
    model = train_live(prepare_matches(df), params=GBDTParams(max_rounds=10, min_data_in_leaf=5), val_months=6,
                       groups=())
    assert model.features == FEATURES
    path = tmp_path / "gbdt_wta.pkl"
    model.save(str(path))
    with pytest.raises(ValueError, match="Neu trainieren: python -m src.models.gbdt --tour wta"):
        MatchPredictor(matches=df, model='gbdt', gbdt_dir=str(tmp_path))
    # Dateien von vor #47 haben gar keinen Eintrag 'groups'
    with open(path, 'rb') as f:
        d = pickle.load(f)
    del d['groups']
    with open(path, 'wb') as f:
        pickle.dump(d, f)
    with pytest.raises(ValueError, match="trainiert mit Feature-Gruppen keine"):
        MatchPredictor(matches=df, model='gbdt', gbdt_dir=str(tmp_path))


# Namensvettern über die Touren (#124), erfundene Namen: Alex Kemp spielte auf der ATP zuletzt 2006, die WTA-Spielerin
# Alex Kemp spielt 2025. Sam Lind gibt es auf beiden Touren mit dem letzten Match am selben Tag.
NAMESAKE_ROWS = [
    ('atp', 'Alex Kemp', 'Bert Hart', '20060301'), ('atp', 'Bert Hart', 'Alex Kemp', '20060401'),
    ('atp', 'Bert Hart', 'Carl Ross', '20250401'), ('atp', 'Sam Lind', 'Carl Ross', '20250301'),
    ('wta', 'Alex Kemp', 'Wendy Lowe', '20250410'), ('wta', 'Wendy Lowe', 'Alex Kemp', '20250501'),
    ('wta', 'Vera Moss', 'Wendy Lowe', '20250201'), ('wta', 'Sam Lind', 'Vera Moss', '20250301'),
    ('atp', 'Alex Stark', 'Bert Hart', '20250403'), ('wta', 'Ava Stark', 'Wendy Lowe', '20250404'),
]


@pytest.fixture(scope="module")
def namesakes():
    rows = [{'tour': t, 'winner_name': w, 'loser_name': l, 'tourney_date': d, 'match_date': d, 'match_num': i,
             'tourney_name': 'Test Open', 'surface': 'Hard', 'round': 'R32', 'score': '6-4 6-4',
             'status': 'completed', 'winner_rank': 50, 'loser_rank': 60}
            for i, (t, w, l, d) in enumerate(NAMESAKE_ROWS)]
    return MatchPredictor(matches=pd.DataFrame(rows), model='elo2')


def test_namesakes_get_wta_suffix(namesakes):
    assert namesakes.tour["Alex Kemp"] == 'atp' and namesakes.tour["Alex Kemp (WTA)"] == 'wta'
    assert namesakes.tour["Sam Lind"] == 'atp' and namesakes.tour["Sam Lind (WTA)"] == 'wta'
    assert "Bert Hart (WTA)" not in namesakes.matches


@pytest.mark.parametrize("name, tour, expected", [
    # ohne Tour: die Namensvetterin mit dem jüngsten Match, nicht der ATP-Spieler von 2006 (Befund #124)
    ("Alex Kemp", None, "Alex Kemp (WTA)"),
    ("Kemp A.", None, "Alex Kemp (WTA)"),
    # mit Tour: nur diese Tour, auch für Kurzformen
    ("Alex Kemp", 'atp', "Alex Kemp"),
    ("Alex Kemp", 'wta', "Alex Kemp (WTA)"),
    ("Kemp, A.", 'atp', "Alex Kemp"),
    ("A. Kemp USA", 'wta', "Alex Kemp (WTA)"),
    # ausdrücklich WTA bleibt WTA, mit widersprechender Tour gibt es keinen Spieler
    ("Alex Kemp (WTA)", None, "Alex Kemp (WTA)"),
    ("Alex Kemp (WTA)", 'wta', "Alex Kemp (WTA)"),
    ("Kemp A. (WTA)", None, "Alex Kemp (WTA)"),
    ("Alex Kemp (WTA)", 'atp', None),
    # letztes Match am selben Tag: ohne Tour keine Wahl, mit Tour eindeutig
    ("Sam Lind", None, None),
    ("Lind S.", None, None),
    ("Sam Lind", 'atp', "Sam Lind"),
    ("Lind S.", 'wta', "Sam Lind (WTA)"),
    # eindeutige Namen wie bisher, aber nie auf der falschen Tour
    ("Bert Hart", None, "Bert Hart"),
    ("Hart B.", None, "Bert Hart"),
    ("Hart B.", 'atp', "Bert Hart"),
    ("Bert Hart", 'wta', None),
    ("Hart B.", 'wta', None),
    ("Alex Stark", 'wta', None),
    ("Alex Stark (WTA)", None, None),
    ("Ava Stark", 'atp', None),
    ("Stark A.", 'wta', "Ava Stark"),
    ("Stark A.", 'atp', "Alex Stark"),
    ("Stark A.", None, None),
    ("Moss", None, "Vera Moss"),
    ("Moss", 'atp', None),
])
def test_resolve_namesakes(namesakes, name, tour, expected):
    assert namesakes.resolve(name, tour) == expected


@pytest.mark.parametrize("a, b, expected", [
    # der Gegner legt die Tour fest, auch gegen den jüngeren Namensvetter
    ("Alex Kemp", "Bert Hart", ("Alex Kemp", "Bert Hart")),
    ("Kemp A.", "Carl Ross", ("Alex Kemp", "Carl Ross")),
    ("Kemp A.", "Wendy Lowe", ("Alex Kemp (WTA)", "Wendy Lowe")),
    ("Lowe W.", "Alex Kemp", ("Wendy Lowe", "Alex Kemp (WTA)")),
    # Gleichstand bei Sam Lind: der Gegner entscheidet
    ("Sam Lind", "Carl Ross", ("Sam Lind", "Carl Ross")),
    ("Lind S.", "Vera Moss", ("Sam Lind (WTA)", "Vera Moss")),
    # beide Namensvettern: die Tour, auf der beide zuletzt gespielt haben (WTA 2025 statt ATP 2006)
    ("Alex Kemp", "Sam Lind", ("Alex Kemp (WTA)", "Sam Lind (WTA)")),
    # ausdrücklich WTA gegen einen ATP-Spieler: keine Tour gemeinsam, jeder für sich
    ("Alex Kemp (WTA)", "Bert Hart", ("Alex Kemp (WTA)", "Bert Hart")),
    ("Unbekannt X.", "Alex Kemp", (None, "Alex Kemp (WTA)")),
])
def test_resolve_pair_namesakes(namesakes, a, b, expected):
    assert namesakes.resolve_pair(a, b) == expected


def test_predict_namesakes_share_tour(namesakes):
    """predict löst beide Namen gemeinsam auf, eine erneute Auflösung der Ergebnisnamen ändert nichts (#124)."""
    pred = namesakes.predict("Alex Kemp", "Bert Hart", surface='Hard')
    assert (pred.player_a, pred.player_b) == ("Alex Kemp", "Bert Hart")
    assert not any('verschiedenen Touren' in w for w in pred.warnings)
    assert pred.prob_a == pytest.approx(namesakes.elo2.prob('atp', "Alex Kemp", "Bert Hart", 'Hard'))

    wta = namesakes.predict("Kemp A.", "Lowe W.", surface='Hard')
    assert (wta.player_a, wta.player_b) == ("Alex Kemp (WTA)", "Wendy Lowe")
    assert wta.prob_a == pytest.approx(namesakes.elo2.prob('wta', "Alex Kemp (WTA)", "Wendy Lowe", 'Hard'))

    for a, b in (("Alex Kemp", "Bert Hart"), ("Kemp A.", "Lowe W."), ("Alex Kemp", "Sam Lind")):
        pa, pb = namesakes.resolve_pair(a, b)
        tour = namesakes.shared_tour(pa, pb)
        for t in (tour, None):
            again = namesakes.predict(pa, pb, surface='Hard', tour=t)
            assert (again.player_a, again.player_b) == (pa, pb)

    # bekannte Tour: nie der Namensvetter der anderen Tour
    assert namesakes.predict("Alex Kemp", "Bert Hart", surface='Hard', tour='wta') is None
    assert namesakes.predict_proba({'player_a': "Sam Lind", 'player_b': "Vera Moss", 'tour': 'atp'}) is None
    assert namesakes.predict_proba({'player_a': "Sam Lind", 'player_b': "Vera Moss", 'tour': 'wta'}) is not None
    assert namesakes.shared_tour("Alex Kemp", "Alex Kemp (WTA)") is None
