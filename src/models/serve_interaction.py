"""Prototyp: Aufschlagstil mal Returnstil (#143).

Binomialmodell für gewonnene Aufschlagpunkte. Für Aufschläger i gegen Returnspieler j auf Belag k gilt

    logit p = c_k + s_i - r_j + U_i · V_j

mit Belag c, Aufschlagstärke s, Returnstärke r und zwei gelernten Vektoren U (Aufschlagstil) und V
(Returnstil) der Länge ``dim``. ``dim=0`` ist der identische Ansatz ohne Interaktion.

Der Fit ist ein Batch-Fit ohne Warmstart auf allen gültigen Matches mit Tag < cutoff. Ziel ist die
aufsummierte binomiale negative Log-Likelihood plus 0.5 * lambda * Quadratsumme je Parametergruppe.
Pro Instanz eine Tour. Nur Forschungsdiagnose, keine Live-Freigabe.
"""

from __future__ import annotations

import json
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

LAMBDA_STRENGTH = 25.0
LAMBDA_FACTOR = 55.0
LAMBDA_SURFACE = 1.0
INIT_SCALE = 0.1
MAXITER = 3000
FTOL = 1e-12
FORMAT_VERSION = 1


@dataclass(frozen=True)
class Match:
    """Ein Match. ``won_a``/``total_a``: von A bei eigenem Aufschlag gewonnene/gespielte Punkte.

    ``None`` steht für unklar (Tag oder Statistik).
    """

    day: int | None
    a: str
    b: str
    surface: str
    won_a: int | None
    total_a: int | None
    won_b: int | None
    total_b: int | None
    walkover: bool = False


def _is_int(x) -> bool:
    return isinstance(x, (int, np.integer)) and not isinstance(x, (bool, np.bool_))


def _valid_name(x) -> bool:
    return isinstance(x, str) and x.strip() != ""


def _valid_pair(won, total) -> bool:
    return _is_int(won) and _is_int(total) and 0 < total and 0 <= won <= total


def _unpack(theta: np.ndarray, k: int, n: int, dim: int):
    c = theta[:k]
    s = theta[k:k + n]
    r = theta[k + n:k + 2 * n]
    o = k + 2 * n
    u = theta[o:o + n * dim].reshape(n, dim)
    v = theta[o + n * dim:o + 2 * n * dim].reshape(n, dim)
    return c, s, r, u, v


def _objective(theta, srv, ret, surf, won, total, k, n, dim):
    """Strafterm-NLL und analytischer Gradient."""
    c, s, r, u, v = _unpack(theta, k, n, dim)
    z = c[surf] + s[srv] - r[ret]
    if dim:
        z = z + np.einsum("ij,ij->i", u[srv], v[ret])
    loss = np.sum(total * np.logaddexp(0.0, z) - won * z)
    loss += 0.5 * (LAMBDA_SURFACE * (c @ c) + LAMBDA_STRENGTH * (s @ s + r @ r)
                   + LAMBDA_FACTOR * (np.sum(u * u) + np.sum(v * v)))

    g = total * expit(z) - won
    grad_c = np.bincount(surf, g, k) + LAMBDA_SURFACE * c
    grad_s = np.bincount(srv, g, n) + LAMBDA_STRENGTH * s
    grad_r = -np.bincount(ret, g, n) + LAMBDA_STRENGTH * r
    grad_u = LAMBDA_FACTOR * u
    grad_v = LAMBDA_FACTOR * v
    if dim:
        np.add.at(grad_u, srv, g[:, None] * v[ret])
        np.add.at(grad_v, ret, g[:, None] * u[srv])
    grad = np.concatenate([grad_c, grad_s, grad_r, grad_u.ravel(), grad_v.ravel()])
    return float(loss), grad


class ServeInteraction:
    def __init__(self, dim: int = 4, seed: int = 0):
        if not _is_int(dim) or dim < 0:
            raise ValueError(f"dim muss eine ganze Zahl >= 0 sein, nicht {dim!r}")
        if not _is_int(seed) or seed < 0:
            raise ValueError(f"seed muss eine nichtnegative ganze Zahl sein, nicht {seed!r}")
        self.dim = int(dim)
        self.seed = int(seed)
        self.cutoff: int | None = None
        self._reset()

    def _reset(self) -> None:
        self.players: list[str] = []
        self.surfaces: list[str] = []
        self.surface_offset = np.zeros(0)
        self.serve = np.zeros(0)
        self.ret = np.zeros(0)
        self.u = np.zeros((0, self.dim))
        self.v = np.zeros((0, self.dim))
        self.converged = True
        self.n_observations = 0
        # Nicht stilles Überspringen: jede ausgelassene Zeile oder Richtung wird gezählt.
        self.counts = {"future": 0, "day": 0, "walkover": 0, "fields": 0, "stats": 0}
        self._pidx: dict[str, int] = {}
        self._sidx: dict[str, int] = {}

    # ------------------------------------------------------------------ Fit

    def fit(self, matches, cutoff: int, *, precondition=False) -> "ServeInteraction":
        if not _is_int(cutoff) or cutoff <= 0:
            raise ValueError(f"cutoff muss eine positive ganze Zahl sein, nicht {cutoff!r}")
        self._reset()
        self.cutoff = int(cutoff)

        rows = []
        for m in matches:
            if not isinstance(m, Match):
                raise TypeError(f"Erwartet Match, bekommen {type(m).__name__}")
            if not _is_int(m.day) or m.day <= 0:
                self.counts["day"] += 1
                continue
            if m.day >= cutoff:
                self.counts["future"] += 1
                continue
            if not isinstance(m.walkover, (bool, np.bool_)):
                raise TypeError(f"walkover muss bool sein, nicht {m.walkover!r}")
            if m.walkover:
                self.counts["walkover"] += 1
                continue
            if not (_valid_name(m.a) and _valid_name(m.b) and _valid_name(m.surface)) or m.a == m.b:
                self.counts["fields"] += 1
                continue
            for srv, ret, won, total in ((m.a, m.b, m.won_a, m.total_a), (m.b, m.a, m.won_b, m.total_b)):
                if _valid_pair(won, total):
                    rows.append((srv, ret, m.surface, int(won), int(total)))
                else:
                    self.counts["stats"] += 1

        # Kanonische Reihenfolge: unabhängig von Eingabereihenfolge und A/B-Tausch.
        rows.sort()
        self.n_observations = len(rows)
        if not rows:
            return self

        self.players = sorted({x[0] for x in rows} | {x[1] for x in rows})
        self.surfaces = sorted({x[2] for x in rows})
        self._pidx = {p: i for i, p in enumerate(self.players)}
        self._sidx = {s: i for i, s in enumerate(self.surfaces)}
        n, k, dim = len(self.players), len(self.surfaces), self.dim

        srv = np.array([self._pidx[x[0]] for x in rows], dtype=np.intp)
        ret = np.array([self._pidx[x[1]] for x in rows], dtype=np.intp)
        surf = np.array([self._sidx[x[2]] for x in rows], dtype=np.intp)
        won = np.array([x[3] for x in rows], dtype=float)
        total = np.array([x[4] for x in rows], dtype=float)

        # Zwei unabhängige kleine Zufallsvektoren, damit die Gradienten nicht bei null hängen.
        rng = np.random.default_rng(self.seed)
        u0 = rng.normal(0.0, INIT_SCALE, (n, dim))
        v0 = rng.normal(0.0, INIT_SCALE, (n, dim))
        theta0 = np.concatenate([np.zeros(k + 2 * n), u0.ravel(), v0.ravel()])

        args = (srv, ret, surf, won, total, k, n, dim)
        objective = _objective
        scale = 1.
        if precondition:
            # #147: stark unterschiedliche Punktzahlen je Spieler und Belag. Nur die
            # Optimierungskoordinaten skalieren, Startwert und Strafterm bleiben gleich.
            a = np.bincount(srv, total, n)
            b = np.bincount(ret, total, n)
            scale = np.sqrt(np.concatenate([
                LAMBDA_SURFACE + 0.25 * np.bincount(surf, total, k),
                LAMBDA_STRENGTH + 0.25 * a, LAMBDA_STRENGTH + 0.25 * b,
                LAMBDA_FACTOR + 0.25 * INIT_SCALE**2 * np.repeat(a, dim),
                LAMBDA_FACTOR + 0.25 * INIT_SCALE**2 * np.repeat(b, dim)]))

            def scaled(x, *params):
                loss, gradient = _objective(x / scale, *params)
                return loss, gradient / scale

            objective = scaled
        res = minimize(objective, theta0 * scale, args=args, jac=True, method="L-BFGS-B",
                       options={"maxiter": MAXITER, "ftol": FTOL})
        if not np.all(np.isfinite(res.x)) or not np.isfinite(res.fun):
            raise FloatingPointError("Fit liefert nicht-endliche Parameter")
        self.converged = bool(res.success)
        if not self.converged:
            warnings.warn(f"ServeInteraction(dim={dim}) nicht konvergiert: {res.message}",
                          RuntimeWarning, stacklevel=2)

        c, s, r, u, v = _unpack(res.x / scale, k, n, dim)
        self.surface_offset, self.serve, self.ret = c.copy(), s.copy(), r.copy()
        self.u, self.v = u.copy(), v.copy()
        return self

    # ------------------------------------------------------------ Vorhersage

    def _check_fitted(self) -> None:
        if self.cutoff is None:
            raise RuntimeError("Modell ist nicht gefittet")

    def interaction(self, server: str, returner: str) -> float:
        """Gelerntes Skalarprodukt U_server · V_returner im Logit; null bei unbekannt oder dim=0."""
        self._check_fitted()
        i, j = self._pidx.get(server), self._pidx.get(returner)
        if self.dim == 0 or i is None or j is None:
            return 0.0
        return float(self.u[i] @ self.v[j])

    def _logit(self, server: str, returner: str, surface: str) -> float:
        if not self.players:
            return 0.0
        k = self._sidx.get(surface)
        # Unbekannter Belag: Mittel der gelernten Beläge.
        z = float(self.surface_offset[k]) if k is not None else float(np.mean(self.surface_offset))
        i, j = self._pidx.get(server), self._pidx.get(returner)
        if i is not None:
            z += float(self.serve[i])
        if j is not None:
            z -= float(self.ret[j])
        return z + self.interaction(server, returner)

    def predict(self, a: str, b: str, surface: str, day: int) -> tuple[float, float]:
        """Wahrscheinlichkeit, einen eigenen Aufschlagpunkt zu gewinnen, für A und B."""
        self._check_fitted()
        if not _is_int(day) or day < self.cutoff:
            raise ValueError(f"Vorhersage für Tag {day!r} vor cutoff {self.cutoff} verboten")
        return float(expit(self._logit(a, b, surface))), float(expit(self._logit(b, a, surface)))

    # ------------------------------------------------------ Speichern/Laden

    def to_dict(self) -> dict:
        self._check_fitted()
        return {
            "version": FORMAT_VERSION, "dim": self.dim, "seed": self.seed, "cutoff": self.cutoff,
            "players": self.players, "surfaces": self.surfaces,
            "surface_offset": self.surface_offset.tolist(), "serve": self.serve.tolist(),
            "ret": self.ret.tolist(), "u": self.u.tolist(), "v": self.v.tolist(),
            "converged": self.converged, "n_observations": self.n_observations,
            "counts": dict(self.counts),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "ServeInteraction":
        if d.get("version") != FORMAT_VERSION:
            raise ValueError(f"Unbekannte Formatversion {d.get('version')!r}")
        m = cls(dim=d["dim"], seed=d["seed"])
        m.cutoff = int(d["cutoff"])
        m.players, m.surfaces = list(d["players"]), list(d["surfaces"])
        n = len(m.players)
        m.surface_offset = np.asarray(d["surface_offset"], dtype=float)
        m.serve = np.asarray(d["serve"], dtype=float)
        m.ret = np.asarray(d["ret"], dtype=float)
        m.u = np.asarray(d["u"], dtype=float).reshape(n, m.dim)
        m.v = np.asarray(d["v"], dtype=float).reshape(n, m.dim)
        if len(m.surface_offset) != len(m.surfaces) or len(m.serve) != n or len(m.ret) != n:
            raise ValueError("Inkonsistente Parameterlängen")
        m.converged = bool(d["converged"])
        m.n_observations = int(d["n_observations"])
        m.counts = {key: int(val) for key, val in d["counts"].items()}
        m._pidx = {p: i for i, p in enumerate(m.players)}
        m._sidx = {s: i for i, s in enumerate(m.surfaces)}
        return m

    def save(self, path) -> None:
        payload = self.to_dict()
        with Path(path).open("x", encoding="utf-8") as f:
            json.dump(payload, f)

    @classmethod
    def load(cls, path) -> "ServeInteraction":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
