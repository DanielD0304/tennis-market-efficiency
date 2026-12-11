"""
Tests für den Diagnose-Befehl (#39) auf erfundenen Vorhersagen und erfundener Historie.
"""
import numpy as np
import pandas as pd
import pytest

from src.evaluation import diagnose


def _history():
    rows = [('atp', 'A', '20240101'), ('atp', 'A', '20240110'), ('atp', 'A', '20240301'),
            ('atp', 'B', '20230101'), ('atp', 'A', '20240301')]
    df = pd.DataFrame([{'tour': t, 'tourney_date': d, 'match_date': d, 'match_num': i, 'round': 'R32',
                        'tourney_id': f't{i}', 'winner_name': w, 'loser_name': 'X'} for i, (t, w, d) in enumerate(rows)])
    return diagnose.player_history(df)


def test_activity_counts_only_earlier_days():
    preds = pd.DataFrame({'tour': ['atp', 'atp'], 'player_a': ['A', 'A'], 'player_b': ['B', 'Neu'],
                          'date': pd.to_datetime(['2024-03-01', '2024-03-02'])})
    act = diagnose.activity(preds, _history())
    # 1.3.: A hat zwei Matches davor (das am selben Tag zählt nicht), B eins vor über 365 Tagen
    assert act.loc[0, 'career'] == 1 and act.loc[0, 'matches_365'] == 0
    assert act.loc[0, 'rest_days'] == pytest.approx(425)  # B: 1.1.2023 -> 1.3.2024
    assert act.loc[0, 'rest_days_known']
    # 2.3.: A hat jetzt vier Matches davor, der unbekannte Spieler keins
    assert act.loc[1, 'career'] == 0 and not act.loc[1, 'rest_days_known']
    assert act.loc[1, 'rest_days'] == pytest.approx(1)  # nur A bekannt


def _predictions(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    p_true = rng.uniform(0.1, 0.9, n)
    label = (rng.random(n) < p_true).astype(int)
    noise = rng.normal(0, 0.08, n)
    return pd.DataFrame({
        'match_id': [f'm{i}' for i in range(n)], 'date': pd.Timestamp('2024-01-01') + pd.to_timedelta(
            rng.integers(0, 700, n), 'D'),
        'tour': np.where(np.arange(n) % 2, 'atp', 'wta'), 'level': np.where(np.arange(n) % 5 == 0, 'itf', 'main'),
        'status': 'completed', 'market_source': np.where(np.arange(n) % 3 == 0, 'bfe', 'ps'),
        'round': rng.choice(['R32', 'QF', 'F'], n), 'tourney_level': rng.choice(['A', 'M', 'G'], n),
        'surface': 'Hard', 'tourney_name': 'Open', 'player_a': 'A', 'player_b': 'B', 'label': label,
        'rank_a': 10, 'rank_b': 20, 'p_market': p_true,
        'p_gbdt': np.clip(p_true + noise, 0.02, 0.98)})


@pytest.fixture(scope='module')
def preds():
    """3000 erfundene Vorhersagen; diagnose.sample und report arbeiten auf Kopien."""
    return _predictions()


def test_cut_table_shares_and_gap(preds):
    s = diagnose.sample(preds, 'gbdt')
    assert set(s['level']) == {'main'} and (s['status'] != 'W/O').all()
    assert s['gap'].mean() > 0  # verrauschtes Modell ist schlechter als der wahre Markt
    for col, edges in diagnose.CUTS.values():
        t = diagnose.cut_table(s, col, edges)
        if t is None:
            continue
        assert t['n'].sum() == len(s)
        assert t['Anteil Matches'].sum() == pytest.approx(1)
        assert t['Anteil am Gap'].sum() == pytest.approx(1)
        assert (t['n'] * t['Gap']).sum() / len(s) == pytest.approx(s['gap'].mean())
    dis = diagnose.cut_table(s, 'disagreement', diagnose.CUTS['Uneinigkeit |p_modell − p_markt|'][1])
    assert list(dis['Gruppe'])[0] == '0–0.03'
    assert dis['Gap'].iloc[-1] > dis['Gap'].iloc[0]  # große Uneinigkeit kostet am meisten


def test_platt_slope_and_top_losses():
    preds = _predictions(n=6000)
    slopes = diagnose.platt_slopes(preds, 'market')
    assert set(slopes['Level']) == {'main', 'itf'}
    assert np.allclose(slopes['Steigung'], 1, atol=0.15)  # der Markt ist hier die wahre Wahrscheinlichkeit
    # zu sichere Vorhersagen -> Steigung < 1
    sharp = preds.assign(p_gbdt=1 / (1 + np.exp(-2 * np.log(preds['p_market'] / (1 - preds['p_market'])))))
    assert (diagnose.platt_slopes(sharp, 'gbdt')['Steigung'] < 0.7).all()

    s = diagnose.sample(preds, 'gbdt').assign(career=5, rest_days=3.0, rest_days_known=True)
    s.loc[s.index[0], 'rank_a'] = 9999
    top = diagnose.top_losses(s, 'gbdt', n=10)
    assert len(top) == 10 and top['Gap'].is_monotonic_decreasing
    assert top['Gap'].iloc[0] == pytest.approx(s['gap'].max())
    assert top['Flags'].str.contains('Karriere < 10').all()


def test_compare_and_report(tmp_path, preds):
    s = diagnose.sample(preds, 'gbdt')
    same = diagnose.compare_cuts(s, s, 'round', None)
    assert np.allclose(same['Differenz'], 0)
    better = diagnose.sample(preds.assign(p_gbdt=preds['p_market']), 'gbdt')
    diff = diagnose.compare_cuts(s, better, 'round', None)
    assert (diff['Differenz'] > 0).all()

    text = diagnose.report(preds, 'gbdt', other=preds, source='a.parquet', other_source='b.parquet', top_n=5)
    assert '## ATP' in text and '## WTA' in text and 'Platt-Steigung' in text
    assert 'Differenz zur Vergleichsdatei' in text and 'Die 5 größten Verluste' in text
    assert 'Tage seit dem letzten Match' not in text  # ohne Historie keine Aktivitäts-Schnitte

    path = tmp_path / 'p.parquet'
    preds.to_parquet(path)
    out = tmp_path / 'd.md'
    diagnose.main(['--predictions', str(path), '--no-history', '--out', str(out), '--tour', 'atp'])
    md = out.read_text(encoding='utf-8')
    assert '## ATP' in md and '## WTA' not in md
