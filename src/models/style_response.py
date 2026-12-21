"""Prototyp für #144: personenspezifische Reaktion auf den Gegnerstil.

Logit für „A gewinnt“:

    elo_logit + s_A - s_B + (c + d_A)·z_B - (c + d_B)·z_A

- ``elo_logit`` ist der feste Ausgangswert (Elo2), ``s`` die Reststärke je Spieler.
- ``z`` ist das Stilprofil (sechs Achsen aus ``src.player_style``), zentriert am Mittel der
  Trainingsprofile und durch die festen ``SCALES`` geteilt. Fehlende Achsen zählen als neutral (0).
- ``c`` ist die gemeinsame Reaktion aller Spieler, ``d_i`` der individuelle Anteil.
  Die Korrektur ist Reaktion A auf Profil B minus Reaktion B auf Profil A, also antisymmetrisch:
  Vertauschen von A und B (mit negiertem ``elo_logit``) ergibt genau ``1 - p``.

Modi: ``strength`` (nur ``s``), ``common`` (``s`` und ``c``), ``individual`` (``s``, ``c`` und ``d``).

Schätzung als logistische Ridge (MAP) mit festen Prior-Standardabweichungen, ohne Optimierung der
Priors: 0.35 je Reststärke und gemeinsamem Koeffizienten, 0.08 je individueller Achse. Wenige
Beobachtungen ziehen ``d_i`` daher gegen null; unbekannte Spieler haben ``s = 0`` und ``d = 0``, also
nur den gemeinsamen Anteil. Gefittet wird nur auf Matches mit ``day < cutoff``; auch die Zentrierung
stammt nur aus diesen Matches. Einen Zeitpuffer setzt der Aufrufer über ``cutoff``.

Grenze: Ist das Profil eines Spielers über die Zeit konstant, ist ``c·z_A`` für ihn eine Konstante
und damit vollständig mit seiner Reststärke ``s_A`` konfundiert. Der gemeinsame Effekt ist dann nur
über den Prior bestimmt. Identifizierbar wird er erst durch zeitliche Variation der Profile; der
individuelle Anteil ``d_A·z_B`` dagegen über die Variation der Gegnerprofile.

``uncertainty`` ist eine Laplace-Näherung: je Spieler der 6x6-Block der Hessematrix von ``d_i``
(Kreuzterme zu anderen Spielern, zu ``s`` und ``c`` werden ignoriert), invertiert zur
Kovarianz. Ausgegeben wird die Standardabweichung des individuellen Logit-Anteils
``d_A·z_B - d_B·z_A`` unter Unabhängigkeit der beiden Blöcke. Unbekannte Spieler tragen die
Prior-Kovarianz bei. In den Modi ohne individuellen Anteil ist der Wert 0.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.optimize import minimize
from scipy.special import expit

from src.player_style import SCALES

MODES = ('strength', 'common', 'individual')
K = len(SCALES)
PRIOR_STRENGTH = 0.35
PRIOR_COMMON = 0.35
PRIOR_INDIVIDUAL = 0.08


@dataclass(frozen=True)
class Match:
    day: int
    a: str
    b: str
    profile_a: tuple[float, ...]
    profile_b: tuple[float, ...]
    elo_logit: float
    won_a: int


class StyleResponse:
    def __init__(self, mode: str = 'individual'):
        if mode not in MODES:
            raise ValueError(f'unbekannter Modus: {mode}')
        self.mode = mode
        self.scales = np.asarray(SCALES, dtype=float)
        self.center = np.zeros(K)
        self.players: dict[str, int] = {}
        self.strength = np.zeros(0)
        self.common = np.zeros(K)
        self.individual = np.zeros((0, K))
        self.cov = np.zeros((0, K, K))

    def _z(self, profile) -> np.ndarray:
        return np.nan_to_num((np.asarray(profile, dtype=float) - self.center) / self.scales)

    def fit(self, matches, cutoff: int) -> 'StyleResponse':
        train = [m for m in matches if m.day < cutoff]
        self.players = {p: i for i, p in enumerate(sorted({x for m in train for x in (m.a, m.b)}))}
        n = len(self.players)
        self.center = np.zeros(K)
        if train:
            profiles = np.array([p for m in train for p in (m.profile_a, m.profile_b)], dtype=float)
            if profiles.shape != (2 * len(train), K) or np.isinf(profiles).any():
                raise ValueError("Ungültige Stilachsen")
            self.center = np.nansum(profiles, axis=0) / np.maximum(1, np.isfinite(profiles).sum(axis=0))
            z = self._z(profiles)
        use_common = self.mode != 'strength'
        use_ind = self.mode == 'individual'

        # Spalten: [Reststärke n | gemeinsam K | individuell n*K]
        size = n + K + n * K
        rows, cols, vals = [], [], []
        block_idx, block_vec = [], []
        for r, m in enumerate(train):
            ia, ib = self.players[m.a], self.players[m.b]
            za, zb = z[2 * r], z[2 * r + 1]
            entries = [(ia, 1.0), (ib, -1.0)]
            if use_common:
                entries += [(n + k, zb[k] - za[k]) for k in range(K)]
            if use_ind:
                entries += [(n + K + ia * K + k, zb[k]) for k in range(K)]
                entries += [(n + K + ib * K + k, -za[k]) for k in range(K)]
                block_idx += [ia, ib]
                block_vec += [zb, -za]
            for c, v in entries:
                rows.append(r)
                cols.append(c)
                vals.append(v)

        sd = np.concatenate([np.full(n, PRIOR_STRENGTH), np.full(K, PRIOR_COMMON),
                             np.full(n * K, PRIOR_INDIVIDUAL)])
        prec = 1.0 / sd ** 2
        w = np.zeros(size)
        eta = np.zeros(0)
        if train:
            X = sparse.csr_matrix((vals, (rows, cols)), shape=(len(train), size))
            y = np.array([m.won_a for m in train], dtype=float)
            off = np.array([m.elo_logit for m in train], dtype=float)

            def objective(w):
                eta = off + X @ w
                nll = np.sum(np.logaddexp(0.0, eta) - y * eta) + 0.5 * np.dot(prec * w, w)
                return nll, X.T @ (expit(eta) - y) + prec * w

            fit = minimize(objective, w, jac=True, method='L-BFGS-B', options={'ftol': 1e-12})
            if not fit.success:
                raise RuntimeError(f"Stil-Fit fehlgeschlagen: {fit.message}")
            w = fit.x
            eta = off + X @ w

        self.strength = w[:n]
        self.common = w[n:n + K]
        self.individual = w[n + K:].reshape(n, K)

        hess = np.zeros((n, K, K))
        if block_idx:
            p = expit(np.repeat(eta, 2))
            vec = np.array(block_vec)
            np.add.at(hess, np.array(block_idx), (p * (1 - p))[:, None, None] * vec[:, :, None] * vec[:, None, :])
        hess += np.eye(K) / PRIOR_INDIVIDUAL ** 2
        self.cov = np.linalg.inv(hess) if n else hess
        return self

    def response(self, player: str) -> np.ndarray:
        """Individueller Anteil d eines Spielers in z-Einheiten; null ohne Historie."""
        i = self.players.get(player)
        return self.individual[i].copy() if i is not None else np.zeros(K)

    def _strength(self, player: str) -> float:
        i = self.players.get(player)
        return float(self.strength[i]) if i is not None else 0.0

    def _cov(self, player: str) -> np.ndarray:
        i = self.players.get(player)
        return self.cov[i] if i is not None else np.eye(K) * PRIOR_INDIVIDUAL ** 2

    def logit(self, m: Match) -> float:
        za, zb = self._z(m.profile_a), self._z(m.profile_b)
        return float(m.elo_logit + self._strength(m.a) - self._strength(m.b)
                     + self.common @ (zb - za)
                     + self.response(m.a) @ zb - self.response(m.b) @ za)

    def predict(self, m: Match) -> float:
        return float(expit(self.logit(m)))

    def uncertainty(self, m: Match) -> float:
        if self.mode != 'individual':
            return 0.0
        za, zb = self._z(m.profile_a), self._z(m.profile_b)
        return math.sqrt(zb @ self._cov(m.a) @ zb + za @ self._cov(m.b) @ za)
