"""
Block-Bootstrap und cluster-robuster Diebold-Mariano für den Log-Loss-Gap (#85), mit erfundenen Daten.
"""
import numpy as np
import pandas as pd
import pytest

from src.evaluation import metrics


def _correlated(n_clusters=300, size=10, cluster_sd=0.05, noise_sd=0.05, mean=0.0, seed=0):
    """Verlust-Differenzen mit gemeinsamem Cluster-Effekt: d = mean + u_cluster + e."""
    rng = np.random.default_rng(seed)
    groups = np.repeat(np.arange(n_clusters), size)
    d = mean + rng.normal(0, cluster_sd, n_clusters)[groups] + rng.normal(0, noise_sd, n_clusters * size)
    return d, groups


def _width(r):
    return r['ci_high'] - r['ci_low']


def test_block_ci_wider_for_correlated_data():
    d, groups = _correlated(cluster_sd=0.05, noise_sd=0.05)
    naive = metrics.paired_bootstrap(d, np.zeros_like(d), n_boot=1000, seed=1)
    block = metrics.paired_bootstrap(d, np.zeros_like(d), n_boot=1000, seed=1, groups=groups)
    assert block['mean_diff'] == pytest.approx(naive['mean_diff'])
    assert block['n_clusters'] == 300 and naive['n_clusters'] == len(d)
    # Design-Effekt 1 + (m-1)·rho = 1 + 9·0,5 = 5,5 -> Breite etwa Faktor 2,3
    assert _width(block) > 1.8 * _width(naive)


def test_block_ci_similar_for_independent_data():
    d, groups = _correlated(cluster_sd=0.0, noise_sd=0.1)
    naive = metrics.paired_bootstrap(d, np.zeros_like(d), n_boot=1000, seed=1)
    block = metrics.paired_bootstrap(d, np.zeros_like(d), n_boot=1000, seed=1, groups=groups)
    assert 0.8 < _width(block) / _width(naive) < 1.25


def test_block_bootstrap_reproducible_and_naive_unchanged():
    d, groups = _correlated(mean=0.01)
    r1 = metrics.paired_bootstrap(d, 0 * d, n_boot=300, seed=7, groups=groups)
    r2 = metrics.paired_bootstrap(d, 0 * d, n_boot=300, seed=7, groups=groups)
    assert r1 == r2
    assert r1 != metrics.paired_bootstrap(d, 0 * d, n_boot=300, seed=8, groups=groups)
    # Jedes Match ein eigener Cluster: gleicher Schätzer wie naiv (andere Zufallszahlen, ähnliche Breite)
    single = metrics.paired_bootstrap(d, 0 * d, n_boot=1000, seed=7, groups=np.arange(len(d)))
    naive = metrics.paired_bootstrap(d, 0 * d, n_boot=1000, seed=7)
    assert 0.85 < _width(single) / _width(naive) < 1.15


def test_block_bootstrap_edge_cases():
    d = np.array([0.1, -0.2, 0.05, 0.3])
    one = metrics.paired_bootstrap(d, 0 * d, n_boot=100, groups=['a'] * 4)
    assert one['n_clusters'] == 1 and one['mean_diff'] == pytest.approx(d.mean())
    assert np.isnan(one['ci_low']) and np.isnan(one['ci_high']) and np.isnan(one['p_value'])
    dm = metrics.diebold_mariano(d, 0 * d, groups=['a'] * 4)
    assert np.isnan(dm['stat']) and np.isnan(dm['p_value'])
    # Fehlende Schlüssel: je Match ein eigener Cluster
    missing = metrics.paired_bootstrap(d, 0 * d, n_boot=100, groups=['a', None, np.nan, 'a'])
    assert missing['n_clusters'] == 3
    empty = metrics.paired_bootstrap([], [], groups=[])
    assert empty['n'] == 0 and np.isnan(empty['mean_diff'])
    with pytest.raises(ValueError):
        metrics.paired_bootstrap(d, 0 * d, groups=['a', 'b'])


def test_go_no_go_without_ci_is_no_go():
    sig = pd.DataFrame([{'model': 'gbdt', 'ci_high': float('nan'), 'p_boot': float('nan'), 'p_dm': float('nan')}])
    assert not metrics.go_no_go(sig, 'gbdt')


def test_cluster_robust_dm():
    d, groups = _correlated(mean=0.004, cluster_sd=0.05, noise_sd=0.05)
    naive = metrics.diebold_mariano(d, 0 * d)
    robust = metrics.diebold_mariano(d, 0 * d, groups=groups)
    assert abs(robust['stat']) < abs(naive['stat']) / 1.8
    assert robust['p_value'] > naive['p_value']
    # Mit jedem Match als eigenem Cluster genau die alte Formel
    same = metrics.diebold_mariano(d, 0 * d, groups=np.arange(len(d)))
    assert same['stat'] == pytest.approx(naive['stat'])


def _frame():
    return pd.DataFrame({
        'tour': ['atp'] * 7,
        'tourney_name': ['Halle', 'Halle', 'Halle', 'Wimbledon', 'Wimbledon', 'M15 Monastir', None],
        'date': pd.to_datetime(['2024-06-17', '2024-06-21', '2024-06-24', '2024-07-01', '2024-07-08',
                                '2024-07-08', '2024-07-08']),
        'player_a': ['A', 'B', 'A', 'C', 'C', 'X', 'Y'],
        'player_b': ['B', 'D', 'E', 'F', 'G', 'C', None],
    })


def test_cluster_keys_tourney_week():
    keys = metrics.cluster_keys(_frame(), 'tourney_week')
    assert keys[0] == keys[1]          # Halle, gleiche Woche (Mo 17.06.)
    assert keys[2] != keys[0]          # nächste Woche
    assert keys[3] != keys[4]          # Wimbledon zweite Woche
    assert len(set(keys)) == 6         # fehlender Turniername -> eigener Cluster
    assert list(metrics.cluster_keys(_frame(), None)) == list(range(7))


def test_cluster_keys_player_week():
    keys = metrics.cluster_keys(_frame(), 'player_week')
    assert keys[0] == keys[1]          # A-B und B-D teilen B in derselben Woche
    assert keys[2] != keys[0]          # A in der nächsten Woche
    assert keys[4] == keys[5]          # C spielt Wimbledon und Monastir in derselben Woche -> verbunden
    assert keys[3] != keys[4]
    assert keys[6] not in set(keys[:6])
    with pytest.raises(ValueError):
        metrics.cluster_keys(_frame(), 'surface')


def test_significance_vs_market_uses_block_by_default():
    rng = np.random.default_rng(3)
    n_t, size = 200, 8
    t = np.repeat(np.arange(n_t), size)
    p_market = rng.uniform(0.3, 0.7, n_t * size)
    label = (rng.random(n_t * size) < p_market).astype(int)
    # Modell mit Fehler je Turnier: korrelierte Verluste innerhalb eines Clusters
    shift = rng.normal(0, 0.15, n_t)[t]
    p_model = np.clip(p_market + np.where(label == 1, shift, -shift), 0.02, 0.98)
    pred = pd.DataFrame({'tour': 'atp', 'tourney_name': [f"T{i}" for i in t],
                         'date': pd.Timestamp('2023-01-02') + pd.to_timedelta(t // 4 * 7, unit='D'),
                         'player_a': [f"a{i}" for i in range(n_t * size)], 'player_b': 'b', 'label': label,
                         'status': '', 'market_source': 'ps', 'p_market': p_market, 'p_gbdt': p_model})
    block = metrics.significance_vs_market(pred, ['market', 'gbdt'], n_boot=500)
    naive = metrics.significance_vs_market(pred, ['market', 'gbdt'], n_boot=500, cluster=None)
    assert block.loc[0, 'n_clusters'] == n_t and naive.loc[0, 'n_clusters'] == n_t * size
    assert block.loc[0, 'mean_diff'] == pytest.approx(naive.loc[0, 'mean_diff'])
    assert (block.loc[0, 'ci_high'] - block.loc[0, 'ci_low']) > (naive.loc[0, 'ci_high'] - naive.loc[0, 'ci_low'])
    seg = metrics.segment_table(pred, 'gbdt', ['market', 'gbdt'], n_boot=100, min_n=50)
    assert 'n_clusters' in seg.columns


def test_experiment_cli_cluster_option():
    from src.evaluation import experiment
    assert experiment.parse_args(['--variants', 'gbdt:seed=1', '--issue', '85']).cluster == 'tourney_week'
    assert experiment.parse_args(['--variants', 'gbdt:seed=1', '--issue', '85', '--cluster', 'none']).cluster == 'none'
    with pytest.raises(SystemExit):
        experiment.parse_args(['--variants', 'gbdt:seed=1', '--issue', '85', '--cluster', 'surface'])


def test_compare_to_base_block_per_scope():
    """Annahmeregel: Cluster je Scope richtig geschnitten (main und itf getrennt), Block-KI breiter als naiv."""
    rng = np.random.default_rng(5)
    n_t, size = 120, 8
    t = np.repeat(np.arange(n_t), size)
    level = np.where(t % 3 == 0, 'itf', 'main')            # 40 ITF- und 80 Haupttour-Turniere
    p_base = rng.uniform(0.3, 0.7, n_t * size)
    label = (rng.random(n_t * size) < p_base).astype(int)
    shift = rng.normal(0, 0.15, n_t)[t]                       # Fehler der Variante je Turnier
    p_var = np.clip(p_base + np.where(label == 1, shift, -shift), 0.02, 0.98)
    pred = pd.DataFrame({'tour': 'atp', 'tourney_name': [f"T{i}" for i in t], 'level': level,
                         'date': pd.Timestamp('2023-01-02') + pd.to_timedelta(t // 4 * 7, unit='D'),
                         'player_a': [f"a{i}" for i in range(n_t * size)], 'player_b': 'b', 'label': label,
                         'status': '', 'market_source': 'ps', 'p_market': p_base, 'p_gbdt': p_base, 'p_var': p_var})
    block = metrics.compare_to_base(pred, ['gbdt', 'var'], n_boot=500).set_index('scope')
    naive = metrics.compare_to_base(pred, ['gbdt', 'var'], n_boot=500, cluster=None).set_index('scope')
    assert block.loc['alle', 'n_clusters'] == n_t
    assert block.loc['main', 'n_clusters'] == 80 and block.loc['itf', 'n_clusters'] == 40
    assert block.loc['main, scharfer Preis', 'n_clusters'] == 80
    assert naive.loc['main', 'n_clusters'] == 80 * size
    for scope in ('alle', 'main', 'itf'):
        assert block.loc[scope, 'mean_diff'] == pytest.approx(naive.loc[scope, 'mean_diff'])
        assert (block.loc[scope, 'ci_high'] - block.loc[scope, 'ci_low']) > \
               (naive.loc[scope, 'ci_high'] - naive.loc[scope, 'ci_low'])
