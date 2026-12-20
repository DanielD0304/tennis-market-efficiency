"""Lernt das Modell die Kombination zweier Spielstile? Nur Simulation (#143).

python -m src.evaluation.simulate_serve
"""
import argparse
from dataclasses import dataclass
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.special import expit, logit

from ..models.serve_interaction import Match, ServeInteraction
from .memprofile import peak_text
from .metrics import paired_bootstrap

PLAYERS = 64
TRAIN_ROUNDS = 48
POINTS = 70
SURFACES = ('Hard', 'Clay', 'Grass')
OFFSET = np.array([0.45, 0.30, 0.60])
WORLDS = 16


@dataclass
class World:
    train: list[Match]
    test: list[Match]
    truth: dict[tuple[str, str], float]
    placebo: dict[str, str]


def _rounds(rng):
    """Kreismethode. Jedes ungeordnete Paar spielt in genau einer Runde."""
    order = rng.permutation(PLAYERS)
    rounds = []
    for _ in range(PLAYERS - 1):
        half = PLAYERS // 2
        rounds.append(np.stack((order[:half], order[half:][::-1]), axis=1))
        order[1:] = np.roll(order[1:], 1)
    rng.shuffle(rounds)
    return np.array(rounds)


def simulate(seed, effect, passes):
    """Gleiche Prüfpaarungen mit denselben Punkten bei einem und vier Trainingsdurchgängen."""
    setup, training, testing = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(3)]
    rounds = _rounds(setup)
    serve, ret = setup.normal(0, 0.25, size=(2, PLAYERS))
    u, v = setup.normal(size=(2, PLAYERS, 4))
    interaction = effect * (u @ v.T) / 2
    strength = serve[:, None] - ret[None, :]
    players = [f'P{i:02}' for i in range(PLAYERS)]
    perm = setup.permutation(players)
    # Eine einzige Permutation für beide Rollen, ohne Fixpunkte.
    placebo = dict(zip(perm, np.roll(perm, 1)))

    def draw(schedule, first, rng):
        a, b = schedule.reshape(-1, 2).T
        surfaces = rng.integers(len(SURFACES), size=len(a))

        def wins(i, j):
            p = expit(OFFSET[surfaces] + strength[i, j] + interaction[i, j])
            return rng.binomial(POINTS, p)

        wa, wb = wins(a, b), wins(b, a)
        return [Match(first + k // (PLAYERS // 2), players[i], players[j], SURFACES[s],
                      int(x), POINTS, int(y), POINTS)
                for k, (i, j, s, x, y) in enumerate(zip(a, b, surfaces, wa, wb))]

    train = []
    for r in range(passes):
        train.extend(draw(rounds[:TRAIN_ROUNDS], 1 + r * TRAIN_ROUNDS, training))
    test = draw(rounds[TRAIN_ROUNDS:], 1 + passes * TRAIN_ROUNDS, testing)
    truth = {(a, b): interaction[i, j] for i, a in enumerate(players) for j, b in enumerate(players)}
    return World(train, test, truth, placebo)


def point_loss(won, total, logits):
    """Mittlerer binomialer Log Loss je Aufschlagpunkt, auch bei extremen Logits stabil."""
    return float((total * np.logaddexp(0., logits) - won * logits).sum() / total.sum())


def evaluate(world, seed):
    """Beide Fits sehen dieselben früheren Matches. Der Prüfblock bleibt vollständig eingefroren."""
    strength, model = (ServeInteraction(dim=d, seed=seed) for d in (0, 4))
    cutoff = world.test[0].day
    for fit in (strength, model):
        fit.fit(world.train, cutoff=cutoff)
        if not fit.converged or fit.n_observations != 2 * len(world.train):
            raise RuntimeError(f'Fit prüfen: Seed {seed}, Dimension {fit.dim}, {fit.counts}')
    values = []
    for m in world.test:
        base = strength.predict(m.a, m.b, m.surface, day=m.day)
        full = model.predict(m.a, m.b, m.surface, day=m.day)
        for side, (i, j, won, total) in enumerate(((m.a, m.b, m.won_a, m.total_a),
                                                   (m.b, m.a, m.won_b, m.total_b))):
            values.append((won, total, base[side], full[side], model.interaction(i, j),
                           model.interaction(world.placebo[i], world.placebo[j]), world.truth[i, j]))
    won, total, base, full, learned, shuffled, truth = np.asarray(values).T
    without = logit(full) - learned
    corr = np.corrcoef(learned, truth)[0, 1] if truth.std() and learned.std() else np.nan
    return dict(strength=point_loss(won, total, logit(base)), full=point_loss(won, total, logit(full)),
                without=point_loss(won, total, without), shuffled=point_loss(won, total, without + shuffled),
                correlation=corr)


def summary():
    for effect in (0., 0.12, 0.32):
        for passes in (1, 4):
            scores = pd.DataFrame([evaluate(simulate(seed, effect, passes), seed) for seed in range(WORLDS)])
            if not np.isfinite(scores[['strength', 'full', 'without', 'shuffled']]).all().all():
                raise ValueError('Ungültige Vorhersage')
            for reference in ('strength', 'without', 'shuffled'):
                result = paired_bootstrap(scores.full, scores[reference], n_boot=2000, seed=0)
                yield dict(effect=effect, passes=passes, reference=reference, worlds=WORLDS,
                           improved=int((scores.full < scores[reference]).sum()),
                           full=scores.full.mean(), baseline=scores[reference].mean(),
                           delta=result['mean_diff'], lo=result['ci_low'], hi=result['ci_high'],
                           correlation=scores.correlation.mean())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--csv', type=Path, help='Neue Datei mit Aggregaten')
    args = parser.parse_args(argv)
    if args.csv and args.csv.exists():
        parser.error('Neuen Dateinamen wählen')
    start = time.process_time()
    table = pd.DataFrame(summary())
    print(table.to_string(index=False))
    if args.csv:
        table.to_csv(args.csv, index=False, mode='x', float_format='%.8f', lineterminator='\n')
    print(f'{time.process_time() - start:.1f} CPU-Sekunden{peak_text()}')


if __name__ == '__main__':
    main()
