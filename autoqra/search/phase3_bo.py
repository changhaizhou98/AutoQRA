"""Matérn-5/2 Gaussian-process proposals on ordinal bit/rank ladders."""

from __future__ import annotations

import math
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
    """Refit length scale and noise ratio by marginal likelihood on each call."""
    scale = float(np.std(y)) or 1.0
    centered = (y - y.mean()) / scale
    d, cross = _distance(x, x), _distance(x, pool)
    best = None
    for length in (0.5, 1.0, 2.0, 4.0, 8.0, 16.0):
        kernel = _matern(d, length)
        for noise in (1e-6, 1e-3, 0.03, 0.2):
            chol = np.linalg.cholesky(kernel + noise * np.eye(len(y)))
            z = np.linalg.solve(chol, centered)
            # Profile out signal variance. A flat observation set still
            # needs an exploratory posterior at unobserved locations.
            var = float(z @ z / len(y)) if centered.any() else 1.0
            nll = 0.5 * (len(y) * np.log(var) + z @ z / var) + np.log(np.diag(chol)).sum()
            if best is None or nll < best[0]:
                best = nll, length, chol, z, var
    _, length, chol, z, var = best
    v = np.linalg.solve(chol, _matern(cross, length))
    gain = (v.T @ z) * scale + y.mean() - y.max()
    std = np.sqrt(np.maximum(1 - (v * v).sum(axis=0), 0) * var) * scale
    ratio = gain / np.maximum(std, 1e-15)
    cdf = np.array([0.5 * (1 + erf(u / sqrt(2))) for u in ratio])
    ei = gain * cdf + std * np.exp(-0.5 * ratio**2) / sqrt(2 * pi)
    if not np.isfinite(ei).all():
        raise FloatingPointError("nonfinite expected improvement")
    return np.maximum(ei, 0)


class PhaseIIBO:
    def __init__(self, evolution, alpha=0.6):
        if not 0 <= alpha <= 1:
            raise ValueError("alpha must be between zero and one")
        self.evo = evolution
        self.alpha = alpha
        self.enc = evolution.enc
        self.observed = evolution.archive

        # Eq. 11 defines y_i once for Phase I. Freeze those scales so a
        # Phase II observation cannot retroactively move the incumbent.
        scores = [row[evolution.metric] for row in self.observed.values()]
        sizes = [row["mem"] for row in self.observed.values()]
        self.p_min, self.m_min = min(scores), min(sizes)
        self.p_scale = max(scores) - self.p_min or 1.0
        self.m_scale = max(sizes) - self.m_min or max(1, evolution.space.hi - evolution.space.lo)

    def utilities(self):
        def utility(row):
            perf = (row[self.evo.metric] - self.p_min) / self.p_scale
            size = (row["mem"] - self.m_min) / self.m_scale
            return self.alpha * perf - (1 - self.alpha) * size

        return {k: float(utility(row)) for k, row in self.observed.items()}

    def order(self, keys):
        u = self.utilities()
        return sorted(
            keys,
            key=lambda k: (-u[k], self.observed[k]["mem"], -self.observed[k][self.evo.metric], k),
        )

    def acquire(self, pool):
        x = np.array([self.enc.ordinal(*key) for key in self.observed], dtype=float)
        q = np.array([self.enc.ordinal(*key) for key in pool], dtype=float)
        avg, std = x.mean(0), x.std(0)
        std[std < 1e-8] = 1.0
        y = np.array(list(self.utilities().values()))
        ei = expected_improvement((x - avg) / std, y, (q - avg) / std)
        pick = int(ei.argmax())
        return list(pool)[pick], float(ei[pick])

    def result(self, history):
        best = self.order(self.observed)[0]
        return dict(
            **self.observed[best], alpha=self.alpha, utility=self.utilities()[best]
        ), history

    def _regions(self, count, diversity, radius):
        selected = []
        for key in self.order(self.observed):
            if all(atomic_distance(*key, *r.center, self.enc) >= diversity for r in selected):
                selected.append(Region(key, radius))
            if len(selected) >= count:
                break
        return selected

    def _pool(self, starts, samples, cap):
        pool = {}
        for i, r in enumerate(starts):
            if cap is not None and r.trials >= cap:
                continue
            for raw in neighborhood(r.center, r.radius, self.evo.space, self.evo.gamma, samples):
                key = self.evo.space.repair(*raw)
                if key not in self.observed:
                    pool.setdefault(key, i)
        return pool

    def run(
        self,
        iterations=3,
        regions=3,
        epsilon_ei=1e-6,
        *,
        region_samples=10,
        region_limit=5,
        diversity=2,
        radius=1,
        min_radius=1,
        max_radius=4,
        grow=2.0,
        shrink=0.5,
    ):
        if (
            iterations < 0
            or regions < 1
            or epsilon_ei < 0
            or diversity < 1
            or region_samples < 1
            or (region_limit is not None and region_limit < 1)
            or not 1 <= min_radius <= radius <= max_radius
            or not grow > 1
            or not 0 < shrink < 1
            or not np.isfinite([grow, shrink, epsilon_ei]).all()
        ):
            raise ValueError("invalid refinement settings")
        starts = self._regions(regions, diversity, radius)
        history = []
        for i in range(iterations):
            pool = self._pool(starts, region_samples, region_limit)
            if not pool:
                break
            key, ei = self.acquire(pool)
            if ei < epsilon_ei:
                break
            region = starts[pool[key]]
            measured = self.evo.assess(key, "refinement")
            # Eq. 18 compares the new utility with the global incumbent.
            u = self.utilities()
            improved = u[key] > max(value for k, value in u.items() if k != key)
            previous = region.radius
            region.update(key, improved, grow, shrink, min_radius, max_radius)
            history.append(
                dict(
                    iteration=i + 1,
                    expected_improvement=ei,
                    pool_size=len(pool),
                    region=pool[key],
                    radius=previous,
                    next_radius=region.radius,
                    improved=improved,
                    **measured,
                )
            )
        return self.result(history)


@dataclass
class Region:
    center: tuple
    radius: int = 1
    trials: int = 0

    def update(self, key, improved, grow, shrink, minimum, maximum):
        self.trials += 1
        if improved:
            self.center = key
            self.radius = min(maximum, math.ceil(grow * self.radius))
        else:
            self.radius = max(minimum, math.floor(shrink * self.radius))


PhaseIIIBO = PhaseIIBO
