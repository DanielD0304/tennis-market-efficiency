"""
Metriken für Wahrscheinlichkeiten und der Vergleich gegen den Markt.

Für Wetten zählt die Kalibrierung, deshalb ist Log Loss die Hauptmetrik (Accuracy nur zur Info).
Verglichen wird immer auf derselben Stichprobe: Matches mit scharfem Marktpreis (Pinnacle, seit
Februar 2026 Betfair Exchange, siehe SHARP_SOURCES), ohne W/O und mit einer Vorhersage von jedem Modell
(common_sample).
"""
import math

import numpy as np
import pandas as pd

EPS = 1e-15
# Marktquellen, gegen die verglichen wird (Durchschnittsquoten sind zu weich für den Benchmark)
SHARP_SOURCES = ('ps', 'bfe')


def _arrays(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    if y.shape != p.shape:
        raise ValueError("y und p müssen gleich lang sein")
    return y, p


def pointwise_log_loss(y, p):
    y, p = _arrays(y, p)
    p = np.clip(p, EPS, 1 - EPS)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def log_loss(y, p):
    return float(np.mean(pointwise_log_loss(y, p)))


def brier(y, p):
    y, p = _arrays(y, p)
    return float(np.mean((p - y) ** 2))


def accuracy(y, p):
    """Anteil richtiger Tipps (p > 0.5 -> A). p = 0.5 zählt als halb richtig."""
    y, p = _arrays(y, p)
    hit = np.where(p == 0.5, 0.5, ((p > 0.5) == (y == 1)).astype(float))
    return float(np.mean(hit))


def calibration_table(y, p, bins=10):
    """Pro Bin (gleich breit auf [0, 1] oder eigene Grenzen): Anzahl, mittleres p, echte Siegquote."""
    y, p = _arrays(y, p)
    edges = np.linspace(0, 1, bins + 1) if np.isscalar(bins) else np.asarray(bins, float)
    idx = np.clip(np.digitize(p, edges[1:-1], right=False), 0, len(edges) - 2)
    rows = []
    for i in range(len(edges) - 1):
        m = idx == i
        if not m.any():
            continue
        rows.append({'bin': f"{edges[i]:.1f}-{edges[i + 1]:.1f}", 'count': int(m.sum()),
                     'mean_p': float(p[m].mean()), 'win_rate': float(y[m].mean()),
                     'diff': float(y[m].mean() - p[m].mean())})
    return pd.DataFrame(rows, columns=['bin', 'count', 'mean_p', 'win_rate', 'diff'])


def ece(y, p, bins=10):
    """Expected Calibration Error: mit der Bin-Größe gewichtete |Siegquote - mittleres p|."""
    table = calibration_table(y, p, bins)
    if table.empty:
        return float('nan')
    return float((table['count'] * table['diff'].abs()).sum() / table['count'].sum())


def summarize(y, p):
    return {'n': len(y), 'log_loss': log_loss(y, p), 'brier': brier(y, p),
            'accuracy': accuracy(y, p), 'ece': ece(y, p)}


# --------------------------------------------------------------- Tests

def _norm_sf(z):
    return 0.5 * math.erfc(z / math.sqrt(2))


# Cluster für Bootstrap und DM (#85): Matches derselben Turnierwoche sind nicht unabhängig (ein Spieler, den das Modell
# falsch einschätzt, verliert in mehreren Runden). Standard ist Turnier × Woche, None = jedes Match einzeln (alt).
CLUSTERS = ('tourney_week', 'player_week')
DEFAULT_CLUSTER = 'tourney_week'


def _week(dates):
    """Montag der Kalenderwoche als Text, fehlendes Datum -> NaN."""
    d = pd.to_datetime(pd.Series(dates), errors='coerce')
    return (d - pd.to_timedelta(d.dt.day_of_week, unit='D')).dt.strftime('%Y-%m-%d')


def cluster_keys(frame, kind=DEFAULT_CLUSTER):
    """
    Cluster je Match für den Block-Bootstrap, als ganze Zahlen (gleiche Zahl = gleicher Cluster).
      'tourney_week': Tour × Turniername × Kalenderwoche des Matchdatums. Ein Grand Slam mit echten Matchdaten
                      zerfällt in zwei Wochen, ITF-Turniere gleichen Namens in aufeinanderfolgenden Wochen bleiben
                      getrennt.
      'player_week':  Matches hängen zusammen, wenn sie in derselben Kalenderwoche einen Spieler teilen
                      (Zusammenhangskomponenten). Zum Vergleich, nicht vorsichtiger: verbindet zwar zwei
                      Turniere desselben Spielers in einer Woche, zerlegt große Turniere aber feiner (frühe
                      Runden ohne gemeinsamen Spieler in der Woche bleiben getrennt; ATP 2020–2026: 1.726
                      Komponenten gegen 516 Turnierwochen).
      None / 'match': jedes Match ein eigener Cluster (naiver Bootstrap).
    Fehlt ein Schlüssel (Turniername, Datum, Spieler), bildet das Match einen eigenen Cluster.
    """
    n = len(frame)
    if kind in (None, 'none', 'match'):
        return np.arange(n)
    if kind not in CLUSTERS:
        raise ValueError(f"Unbekannter Cluster {kind!r}, erlaubt: {', '.join(CLUSTERS)} oder None")
    week = _week(frame['date'].to_numpy() if 'date' in frame else [pd.NaT] * n).to_numpy(object)
    tour = frame['tour'].astype(str).to_numpy(object) if 'tour' in frame else np.full(n, '', object)
    if kind == 'tourney_week':
        name = frame['tourney_name'].to_numpy(object) if 'tourney_name' in frame else np.full(n, None, object)
        missing = pd.isna(name) | pd.isna(week)
        keys = pd.Series([f"{t}|{nm}|{w}" for t, nm, w in zip(tour, name, week)], dtype=object)
        keys[missing] = [f"#einzeln{i}" for i in np.flatnonzero(missing)]
        return pd.factorize(keys)[0]
    # player_week: Union-Find über die Knoten (Tour, Spieler, Woche)
    a = frame['player_a'].to_numpy(object) if 'player_a' in frame else np.full(n, None, object)
    b = frame['player_b'].to_numpy(object) if 'player_b' in frame else np.full(n, None, object)
    parent = {}

    def find(x):
        root = x
        while parent.setdefault(root, root) != root:
            root = parent[root]
        while parent[x] != root:
            parent[x], x = root, parent[x]
        return root

    roots = []
    for i in range(n):
        nodes = [(tour[i], pl, week[i]) for pl in (a[i], b[i]) if not pd.isna(pl) and not pd.isna(week[i])]
        if not nodes:
            roots.append(('#einzeln', i))
            continue
        r0 = find(nodes[0])
        for node in nodes[1:]:
            r1 = find(node)
            if r1 != r0:
                parent[r1] = r0
        roots.append(nodes[0])
    return pd.factorize(pd.Series([find(r) if r[0] != '#einzeln' else r for r in roots], dtype=object))[0]


def _clusters(groups, n):
    """groups -> Codes 0..G-1; NaN/None wird je Match ein eigener Cluster."""
    g = pd.Series(np.asarray(groups, dtype=object))
    if len(g) != n:
        raise ValueError("groups muss so lang sein wie die Verluste")
    missing = g.isna().to_numpy()
    if missing.any():
        g = g.copy()
        g[missing] = [f"#einzeln{i}" for i in np.flatnonzero(missing)]
    return pd.factorize(g)[0]


def paired_bootstrap(loss_model, loss_ref, n_boot=2000, seed=0, groups=None):
    """
    Gepaarter Bootstrap auf d = loss_model - loss_ref (je Match). d < 0: Modell ist besser.
    Gibt mittlere Differenz, 95-%-KI und zweiseitigen p-Wert (H0: E[d] = 0) zurück.

    groups=None: jedes Match wird einzeln gezogen (naiv, wie vor #85). Mit groups (ein Schlüssel je Match, z.B. aus
    cluster_keys) werden ganze Cluster mit Zurücklegen gezogen, der Mittelwert einer Ziehung ist Summe der d durch
    Zahl der Matches (Block-Bootstrap). Fehlende Schlüssel zählen als eigener Cluster. Bei weniger als zwei Clustern
    lässt sich keine Streuung schätzen: KI und p-Wert sind dann NaN.
    """
    d = np.asarray(loss_model, float) - np.asarray(loss_ref, float)
    n = len(d)
    nan = float('nan')
    if n == 0:
        return {'n': 0, 'n_clusters': 0, 'mean_diff': nan, 'ci_low': nan, 'ci_high': nan, 'p_value': nan}
    rng = np.random.default_rng(seed)
    if groups is None:
        n_clusters = n
        means = np.empty(n_boot)
        for b in range(n_boot):
            means[b] = d[rng.integers(0, n, n)].mean()
    else:
        codes = _clusters(groups, n)
        n_clusters = int(codes.max()) + 1
        if n_clusters < 2:
            return {'n': n, 'n_clusters': n_clusters, 'mean_diff': float(d.mean()), 'ci_low': nan, 'ci_high': nan,
                    'p_value': nan}
        sums = np.bincount(codes, weights=d, minlength=n_clusters)
        sizes = np.bincount(codes, minlength=n_clusters).astype(float)
        means = np.empty(n_boot)
        step = max(1, min(n_boot, 2_000_000 // n_clusters))  # Ziehungen in Blöcken, damit der Speicher reicht
        for start in range(0, n_boot, step):
            k = min(step, n_boot - start)
            counts = rng.multinomial(n_clusters, np.full(n_clusters, 1.0 / n_clusters), size=k).astype(float)
            means[start:start + k] = (counts @ sums) / (counts @ sizes)
    # p-Wert: Anteil der um den Mittelwert zentrierten Bootstrap-Mittel, die mindestens so extrem sind
    centered = means - d.mean()
    p_value = float(np.mean(np.abs(centered) >= abs(d.mean())))
    low, high = np.percentile(means, [2.5, 97.5])
    return {'n': n, 'n_clusters': n_clusters, 'mean_diff': float(d.mean()), 'ci_low': float(low),
            'ci_high': float(high), 'p_value': max(p_value, 1.0 / n_boot)}


def diebold_mariano(loss_model, loss_ref, groups=None):
    """
    Diebold-Mariano-Test (h = 1) auf d = loss_model - loss_ref, Normal-Approximation, zweiseitig.
    groups=None: Matches als unabhängig angenommen (wie vor #85). Mit groups cluster-robuste Varianz des Mittels:
    Var = G/(G-1) · Σ_g (Σ_{i∈g} (d_i - d̄))² / n². Mit jedem Match als eigenem Cluster ist das genau die alte Formel.
    Bei weniger als zwei Clustern NaN.
    """
    d = np.asarray(loss_model, float) - np.asarray(loss_ref, float)
    n = len(d)
    if groups is None:
        if n < 2 or d.std(ddof=1) == 0:
            return {'n': n, 'stat': float('nan'), 'p_value': float('nan')}
        stat = d.mean() / (d.std(ddof=1) / math.sqrt(n))
        return {'n': n, 'stat': float(stat), 'p_value': float(2 * _norm_sf(abs(stat)))}
    codes = _clusters(groups, n)
    n_clusters = int(codes.max()) + 1 if n else 0
    if n_clusters < 2:
        return {'n': n, 'n_clusters': n_clusters, 'stat': float('nan'), 'p_value': float('nan')}
    resid = np.bincount(codes, weights=d - d.mean(), minlength=n_clusters)
    var = n_clusters / (n_clusters - 1) * float(np.sum(resid ** 2)) / n ** 2
    if var <= 0:
        return {'n': n, 'n_clusters': n_clusters, 'stat': float('nan'), 'p_value': float('nan')}
    stat = d.mean() / math.sqrt(var)
    return {'n': n, 'n_clusters': n_clusters, 'stat': float(stat), 'p_value': float(2 * _norm_sf(abs(stat)))}


# --------------------------------------------------------- Vergleich

def common_sample(predictions, models, sources=SHARP_SOURCES):
    """
    Gleiche Stichprobe für alle: scharfer Marktpreis vorhanden (sources=None: egal), kein W/O,
    p von jedem Modell.
    """
    cols = [f'p_{m}' for m in models]
    mask = predictions['status'] != 'W/O'
    if sources is not None:
        mask &= predictions['market_source'].isin(sources)
    return predictions[mask & predictions[cols].notna().all(axis=1)]


def metric_table(predictions, models, by='year', sources=SHARP_SOURCES):
    """Log Loss, Brier, Accuracy, ECE pro Modell und Gruppe (Standard: Jahr) plus 'Gesamt'."""
    sample = common_sample(predictions, models, sources)
    groups = [(str(k), g) for k, g in sample.groupby(by)] if by else []
    groups.append(('Gesamt', sample))
    rows = []
    for key, g in groups:
        for m in models:
            if len(g) == 0:
                continue
            rows.append({by or 'group': key, 'model': m, **summarize(g['label'], g[f'p_{m}'])})
    return pd.DataFrame(rows)


def _groups(sample, cluster):
    """Cluster-Schlüssel für cluster_keys oder None (naiv)."""
    return None if cluster in (None, 'none', 'match') else cluster_keys(sample, cluster)


def significance_vs_market(predictions, models, n_boot=2000, seed=0, ref_model='market', sources=SHARP_SOURCES,
                           cluster=DEFAULT_CLUSTER):
    """
    Log-Loss-Differenz jedes Modells gegen den Markt (oder ref_model): Bootstrap-KI, Bootstrap- und
    DM-p-Wert. Negativ = besser als die Referenz. cluster: Block-Bootstrap und cluster-robuster DM über
    cluster_keys (Standard Turnier × Woche, #85), None = jedes Match einzeln (naiv).
    """
    sample = common_sample(predictions, models, sources)
    ref = pointwise_log_loss(sample['label'], sample[f'p_{ref_model}'])
    groups = _groups(sample, cluster)
    rows = []
    for m in models:
        if m == ref_model:
            continue
        loss = pointwise_log_loss(sample['label'], sample[f'p_{m}'])
        boot = paired_bootstrap(loss, ref, n_boot=n_boot, seed=seed, groups=groups)
        dm = diebold_mariano(loss, ref, groups=groups)
        rows.append({'model': m, 'n': boot['n'], 'n_clusters': boot['n_clusters'], 'mean_diff': boot['mean_diff'],
                     'ci_low': boot['ci_low'],
                     'ci_high': boot['ci_high'], 'p_boot': boot['p_value'], 'dm_stat': dm['stat'],
                     'p_dm': dm['p_value']})
    return pd.DataFrame(rows)


def compare_to_base(predictions, models, base='gbdt', n_boot=2000, seed=0, levels=('main', 'challenger', 'itf'),
                    cluster=DEFAULT_CLUSTER):
    """
    Varianten gegen ein Basismodell auf derselben Stichprobe (gespielte Matches mit p von allen Modellen):
    Log-Loss-Differenz Variante - Basis mit Bootstrap-KI, je Level und gesamt, dazu 'main, scharfer Preis' mit dem
    Log Loss des Markts. quarters_better: in wie vielen Quartalen die Variante besser ist (z.B. '9/12').
    Die Annahmeregel darauf wendet evaluation/experiment.decide an. cluster wie bei significance_vs_market
    (Standard Block-Bootstrap über Turnier × Woche, None = naiv).
    """
    variants = [m for m in models if m not in (base, 'market')]
    sample = common_sample(predictions, [base] + variants, sources=None)
    level = sample['level'] if 'level' in sample else pd.Series('main', index=sample.index)
    scopes = [('alle', pd.Series(True, index=sample.index))] + [(lv, level == lv) for lv in levels]
    if 'p_market' in sample:
        scopes.append(('main, scharfer Preis', (level == 'main') & sample['market_source'].isin(SHARP_SOURCES)
                       & sample['p_market'].notna()))
    quarter = pd.PeriodIndex(sample['date'], freq='Q')
    groups = _groups(sample, cluster)
    rows = []
    for scope, mask in scopes:
        mask = mask.to_numpy()
        if not mask.any():
            continue
        g = sample[mask]
        loss_base = pointwise_log_loss(g['label'], g[f'p_{base}'])
        q = quarter[mask]
        for m in variants:
            loss = pointwise_log_loss(g['label'], g[f'p_{m}'])
            boot = paired_bootstrap(loss, loss_base, n_boot=n_boot, seed=seed,
                                    groups=None if groups is None else groups[mask])
            per_quarter = pd.Series(loss - loss_base).groupby(np.asarray(q.astype(str))).mean()
            row = {'scope': scope, 'model': m, 'n': boot['n'], 'n_clusters': boot['n_clusters'],
                   f'll_{base}': float(loss_base.mean()),
                   'll_model': float(loss.mean()), 'mean_diff': boot['mean_diff'], 'ci_low': boot['ci_low'],
                   'ci_high': boot['ci_high'], 'p_boot': boot['p_value'],
                   'quarters_better': f"{int((per_quarter < 0).sum())}/{len(per_quarter)}"}
            if scope == 'main, scharfer Preis':
                row['ll_market'] = log_loss(g['label'], g['p_market'])
            rows.append(row)
    return pd.DataFrame(rows)


def go_no_go(significance, model='blend', alpha=0.05):
    """
    Go nur, wenn das Modell (Blend, Stack) den Log Loss des Markts signifikant senkt:
    obere KI-Grenze der Differenz < 0 und beide p-Werte (Bootstrap, Diebold-Mariano) < alpha.
    Ob die Werte aus dem Block-Bootstrap (Standard seit #85) oder naiv stammen, entscheidet der Aufruf von
    significance_vs_market. Fehlt die KI (z.B. nur ein Cluster), ist es NO-GO.
    """
    row = significance[significance['model'] == model]
    if row.empty:
        return False
    r = row.iloc[0]
    p_dm = r['p_dm'] if 'p_dm' in r and pd.notna(r['p_dm']) else 0.0
    return bool(r['ci_high'] < 0 and r['p_boot'] < alpha and p_dm < alpha)


def segments(predictions, odds_edges=(0.6, 0.75)):
    """Segment-Spalten für den Vergleich: Quotenbereich (Favoriten-p des Markts), Turnierstufe, Untergrund."""
    p = predictions['p_market'].to_numpy(float)
    fav = np.maximum(p, 1 - p)
    edges = [0.5, *odds_edges, 1.0]
    labels = [f"Fav {lo:.2f}-{hi:.2f}" for lo, hi in zip(edges[:-1], edges[1:])]
    band = pd.Series(np.array(labels, dtype=object)[np.clip(np.digitize(fav, odds_edges), 0, len(labels) - 1)],
                     index=predictions.index)
    unknown = pd.Series('unbekannt', index=predictions.index)
    level = predictions['tourney_level'].astype(str) if 'tourney_level' in predictions else unknown
    surface = predictions['surface'].astype(str) if 'surface' in predictions else unknown
    return {'Quotenbereich': band, 'Turnierstufe': level, 'Untergrund': surface}


def segment_table(predictions, model, models=None, ref_model='market', n_boot=500, seed=0, min_n=200,
                  cluster=DEFAULT_CLUSTER):
    """
    Log-Loss-Differenz Modell - Referenz je Segment (Quotenbereich, Turnierstufe, Untergrund) auf der
    gemeinsamen Stichprobe, mit Bootstrap-KI (cluster wie bei significance_vs_market). Segmente mit weniger als
    min_n Matches fallen weg.
    """
    sample = common_sample(predictions, models or [ref_model, model])
    groups = _groups(sample, cluster)
    loss_m = pointwise_log_loss(sample['label'], sample[f'p_{model}'])
    loss_r = pointwise_log_loss(sample['label'], sample[f'p_{ref_model}'])
    rows = []
    for kind, values in segments(sample).items():
        for key in sorted(values.unique()):
            m = (values == key).to_numpy()
            if m.sum() < min_n:
                continue
            boot = paired_bootstrap(loss_m[m], loss_r[m], n_boot=n_boot, seed=seed,
                                    groups=None if groups is None else groups[m])
            rows.append({'segment': kind, 'value': key, 'n': int(m.sum()), 'n_clusters': boot['n_clusters'],
                         f'll_{model}': float(loss_m[m].mean()),
                         f'll_{ref_model}': float(loss_r[m].mean()), 'mean_diff': boot['mean_diff'],
                         'ci_low': boot['ci_low'], 'ci_high': boot['ci_high'], 'p_boot': boot['p_value']})
    return pd.DataFrame(rows)
