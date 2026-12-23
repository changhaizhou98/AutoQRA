"""Bayesian proposals. All selected points go through the same evaluation path."""

from __future__ import annotations

from dataclasses import dataclass
from math import erf, pi, sqrt

import numpy as np

from .neighbors import atomic_distance, neighborhood


def _distance(x, y):
    return np.sqrt(np.maximum((x * x).sum(1)[:, None] + (y * y).sum(1)[None, :] - 2 * x @ y.T, 0))


def _matern(d, length):
    z = sqrt(5) * d / length
    return (1 + z + z * z / 3) * np.exp(-z)


def expected_improvement(x, y, pool):
    """Matérn-5/2 GP, zero prior mean after centering. Compare length scales by LML."""
    scale = float(np.std(y)) or 1.0
    standardized = (y - y.mean()) / scale
    d, cross = _distance(x, x), _distance(x, pool)
    best = None
    for length in (0.5, 1.0, 2.0, 4.0, 8.0):
        cov = _matern(d, length) + 1e-5 * np.eye(len(y))
        chol = np.linalg.cholesky(cov)
        z = np.linalg.solve(chol, standardized)
        nll = 0.5 * z @ z + np.log(np.diag(chol)).sum()
        if best is None or nll < best[0]:
            best = nll, length, chol, z
    _, length, chol, z = best
    v = np.linalg.solve(chol, _matern(cross, length))
    gain = (v.T @ z) * scale + y.mean() - y.max()
    std = np.sqrt(np.maximum(1 - (v * v).sum(axis=0), 0)) * scale
    ratio = gain / np.maximum(std, 1e-15)
    cdf = np.array([0.5 * (1 + erf(u / sqrt(2))) for u in ratio])
    ei = gain * cdf + std * np.exp(-0.5 * ratio**2) / sqrt(2 * pi)
    if not np.isfinite(ei).all():
        raise FloatingPointError("nonfinite expected improvement")
    return np.maximum(ei, 0)


@dataclass
class Region:
    center: tuple
    radius: int = 1


class PhaseIIIBO:
    def __init__(self, evolution, alpha=0.6):
        if not 0 <= alpha <= 1:
            raise ValueError("alpha must be between zero and one")
        self.evo = evolution
        self.alpha = alpha
        self.enc = evolution.enc
        self.observed = evolution.archive

    def utilities(self):
        def unit(a):
            span = np.ptp(a)
            return (a - a.min()) / span if span else np.zeros_like(a)

        perf = np.array([r[self.evo.metric] for r in self.observed.values()])
        mem = np.array([r["mem"] for r in self.observed.values()])
        y = self.alpha * unit(perf) - (1 - self.alpha) * unit(mem)
        return dict(zip(self.observed, map(float, y)))

    def order(self, keys):
        u = self.utilities()
        return sorted(
            keys,
            key=lambda k: (-u[k], self.observed[k]["mem"], -self.observed[k][self.evo.metric], k),
        )

    def _regions(self, count):
        selected = []
        for key in self.order(next(self.evo.fronts())):
            if all(atomic_distance(*key, *r.center, self.enc) >= 2 for r in selected):
                selected.append(Region(key))
            if len(selected) >= count:
                break
        return selected

    def run(self, iterations=1, regions=3, epsilon_ei=1e-6):
        if iterations < 0 or regions < 1 or epsilon_ei < 0 or not np.isfinite(epsilon_ei):
            raise ValueError("invalid refinement settings")
        starts = self._regions(regions)
        history = []
        for i in range(iterations):
            pool = {}
            for j, region in enumerate(starts):
                for raw in neighborhood(region.center, self.enc, region.radius, self.evo.space.rng):
                    candidate = self.evo.space.repair(*raw)
                    if candidate not in self.observed:
                        pool.setdefault(candidate, j)
            if not pool:
                break
            x = np.array([self.enc.ordinal(*key) for key in self.observed], dtype=float)
            queries = np.array([self.enc.ordinal(*key) for key in pool], dtype=float)
            avg, std = x.mean(0), x.std(0)
            std[std < 1e-8] = 1.0
            y = np.array(list(self.utilities().values()))
            ei = expected_improvement((x - avg) / std, y, (queries - avg) / std)
            pick = int(ei.argmax())
            if ei[pick] < epsilon_ei:
                break
            key = list(pool)[pick]
            region = starts[pool[key]]
            measured = self.evo.assess(key, "refinement")
            improved = self.order([region.center, key])[0] == key
            history.append(
                dict(
                    iteration=i + 1,
                    expected_improvement=float(ei[pick]),
                    pool_size=len(pool),
                    region=pool[key],
                    radius=region.radius,
                    improved=improved,
                    **measured,
                )
            )
            if improved:
                region.center = key
                region.radius = min(4, region.radius + 1)
            else:
                region.radius = max(1, region.radius - 1)
        best = self.order(self.observed)[0]
        return dict(
            **self.observed[best], alpha=self.alpha, utility=self.utilities()[best]
        ), history
