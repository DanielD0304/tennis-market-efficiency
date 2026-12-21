"""Individuelle Reaktionen auf neue Gegnerpaare, nur Simulation (#144)."""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

from ..models.style_response import MODES, Match, StyleResponse
from ..player_style import SCALES
from .memprofile import peak_text
from .metrics import log_loss, paired_bootstrap

PLAYERS = 80
WORLDS = 24


def schedule(rng):
    order = rng.permutation(PLAYERS)
    rounds = []
    for _ in range(PLAYERS - 1):
        rounds.append(np.column_stack((order[:40], order[40:][::-1])))
        order[1:] = np.roll(order[1:], 1)
    rng.shuffle(rounds)
    return np.array(rounds)


def simulate(seed, effect):
    """None steht für reine Stärke. Pro Welt verschachtelte Historien und gleicher Prüfblock."""
    rng, train, test = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(3)]
    rounds = schedule(rng)
    elo = rng.normal(0, .8, PLAYERS)
    residual = rng.normal(0, .35, PLAYERS)
    common = rng.normal(0, .08, 6) * (effect is not None)
    individual = rng.normal(size=(PLAYERS, 6)) * (effect or 0)
    style = rng.normal(0, np.sqrt(.9), (PLAYERS, 6))

    def draw(random, fixtures, first_day):
        a, b = fixtures.reshape(-1, 2).T
        x, y = style[a], style[b]
        x = x + random.normal(0, np.sqrt(.1), x.shape)
        y = y + random.normal(0, np.sqrt(.1), y.shape)
        offset = elo[a] - elo[b]
        personal = (individual[a] * y - individual[b] * x).sum(axis=1)
        p = expit(offset + residual[a] - residual[b] + (y - x) @ common + personal)
        results = random.binomial(1, p)
        profiles_a, profiles_b = x * SCALES, y * SCALES
        rows = [Match(first_day + i // 40, f"P{a[i]}", f"P{b[i]}", tuple(profiles_a[i]),
                      tuple(profiles_b[i]), float(offset[i]), int(results[i])) for i in range(len(p))]
        return rows, p, personal

    history = draw(train, rounds[np.arange(180) % 59], 1)[0]
    return history, *draw(test, rounds[59:], 181)


def evaluate(world, n):
    history, test, p, personal = world
    predictions, fits = {}, {}
    for mode in MODES:
        model = fits[mode] = StyleResponse(mode).fit(history[:40 * n], cutoff=n + 1)
        predictions[mode] = np.array([model.predict(m) for m in test])
    labels = [m.won_a for m in test]
    result = {k: log_loss(p, pred) for k, pred in predictions.items()}
    result.update({k + "_observed": log_loss(labels, pred) for k, pred in predictions.items()})
    if not np.isfinite(list(result.values())).all():
        raise ValueError("Ungültige Vorhersage")
    if personal.std() > 0:
        model = fits["individual"]
        change = [model.response(m.a) @ ((m.profile_b - model.center) / model.scales)
                  - model.response(m.b) @ ((m.profile_a - model.center) / model.scales) for m in test]
        result["correlation"] = np.corrcoef(personal, change)[0, 1]
    return result


def summary():
    for effect in (None, 0., .04, .12):
        cases = {n: [] for n in (20, 60, 180)}
        for seed in range(WORLDS):
            world = simulate(seed, effect)
            for n, rows in cases.items():
                rows.append(evaluate(world, n))
        for n, rows in cases.items():
            f = pd.DataFrame(rows)
            for ref in MODES[:2]:
                b = paired_bootstrap(f.individual, f[ref], n_boot=2000, seed=0)
                yield dict(scenario="strength" if effect is None else f"{effect:.2f}", matches=n,
                           reference=ref, worlds=len(f), better=int((f.individual < f[ref]).sum()),
                           loss=f.individual.mean(), baseline=f[ref].mean(),
                           delta=b["mean_diff"], lo=b["ci_low"], hi=b["ci_high"],
                           observed=(f.individual_observed - f[ref + "_observed"]).mean(),
                           correlation=f.correlation.mean() if effect else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()
    if args.csv and args.csv.exists():
        parser.error("Neuen Dateinamen wählen")
    start = time.process_time()
    table = pd.DataFrame(summary())
    if args.csv:
        table.to_csv(args.csv, index=False, mode="x", float_format="%.8f", lineterminator="\n")
    print(table.to_string(index=False))
    print(f"{time.process_time() - start:.1f} CPU-Sekunden{peak_text()}")


if __name__ == "__main__":
    main()
