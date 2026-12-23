"""Pareto survival on measured final-step observations or an explicit proxy-only run."""

from __future__ import annotations

import math
import random

import numpy as np

from ..core.config import ConfigEncoding
from ..core.memory import MemoryModel
from ..core.pareto import crowding_distance, hypervolume_2d, non_dominated_sort
from ..evaluation.proxy import ProxyEvaluator
from .neighbors import adjacent, freeze
from .operators import Space
from .screening import promote


def summary(row):
    return {k: v for k, v in row.items() if k not in ("validation", "train_losses")}


class PhaseIIEvolution:
    def __init__(self, cfg, imp, evaluator=None, *, max_lowbit_fraction=1.0, target_avg_bits=None):
        self.cfg = cfg
        self.enc = ConfigEncoding(cfg.Q, cfg.R)
        self.mem = MemoryModel(cfg)
        self.space = Space(self.enc, imp, self.mem, random.Random(cfg.seed), max_lowbit_fraction)
        self.evaluator = evaluator
        self.metric = "phigh" if evaluator is not None else "proxy_score"
        if evaluator is None:
            self.proxy = ProxyEvaluator(cfg, imp, self.mem, self.enc, target_avg_bits)
        elif target_avg_bits is not None:
            raise ValueError("target_avg_bits is a proxy-only option")
        self.archive = {}
        self.seen = set()
        self.screening = []
        self.pairs = {}

    def assess(self, key, stage):
        if key in self.archive:
            raise ValueError("duplicate final allocation")
        if self.evaluator is None:
            score, size = self.proxy.evaluate(*key, self.cfg.budget_bytes)
            row = {
                "q": list(key[0]),
                "r": list(key[1]),
                "proxy_score": score,
                "mem": size,
                "stage": stage,
            }
        else:
            row = self.evaluator.measure(key, self.evaluator.steps[-1], stage)
        self.archive[key] = summary(row)
        return self.archive[key]

    def evaluate_batch(self, batch, promote_k, eta, generation):
        if self.evaluator is not None:
            # Every survivor continues its own optimizer state. No predictions
            # can reach assess(), the Pareto front or the GP as a measurement.
            screening = {}
            ladder = self.evaluator.steps
            for rung, step in enumerate(ladder[:-1]):
                rows = [self.evaluator.measure(k, step, "screen") for k in batch]
                screening[step] = rows
                keep = (
                    promote_k
                    if rung == len(ladder) - 2
                    else max(promote_k, math.ceil(len(batch) / eta))
                )
                survivors, method = promote(
                    rows, self.pairs.get(step, []), self.enc, min(len(batch), keep)
                )
                self.screening.append(
                    {
                        "generation": generation,
                        "steps": step,
                        "method": method,
                        "promoted": [i in survivors for i in range(len(rows))],
                    }
                )
                for i, key in enumerate(batch):
                    if i not in survivors:
                        self.evaluator.discard(key)
                batch = [batch[i] for i in survivors]
        for key in batch:
            self.assess(key, "evolution")
        if self.evaluator is not None:
            for step, rows in screening.items():
                for row in rows:
                    key = freeze(row["q"], row["r"])
                    if key in self.archive:
                        self.pairs.setdefault(step, []).append(
                            (summary(row), self.archive[key]["phigh"])
                        )

    def fronts(self):
        keys = list(self.archive)
        points = [(-r[self.metric], r["mem"]) for r in self.archive.values()]
        for front in non_dominated_sort(points):
            distance = crowding_distance(points, front)
            yield [keys[i] for i in sorted(front, key=lambda i: (-distance[i], points[i]))]

    def _batch(self, parents, count, gamma):
        batch = []

        def add(key):
            if key not in self.seen:
                self.seen.add(key)
                batch.append(key)

        if not parents:
            parents = [self.space.warm_start()]
            add(parents[0])
        for _ in range(count * 16):
            if len(batch) >= count:
                break
            add(self.space.offspring(parents, gamma))
        # Degenerate priors or tight budgets can concentrate proposals.
        for center in parents:
            if len(batch) >= count:
                break
            for key in adjacent(center, self.enc):
                if len(batch) >= count:
                    break
                add(self.space.repair(*key))
        return batch

    def run(
        self,
        pop_size=3,
        generations=1,
        promote_k=1,
        gamma=1.5,
        eta=2,
        hv_patience=3,
        hv_tolerance=1e-4,
    ):
        if not 1 <= promote_k <= pop_size or generations < 1 or not gamma > 0 or not eta > 1:
            raise ValueError("invalid population, promotion count, generations, gamma or eta")
        if (
            hv_patience < 1
            or not hv_tolerance >= 0
            or not np.isfinite([gamma, eta, hv_tolerance]).all()
        ):
            raise ValueError("invalid evolution settings")
        parents, hv_hist = [], []
        stale = 0
        for generation in range(generations):
            batch = self._batch(parents, pop_size, gamma)
            if not batch:
                break
            self.evaluate_batch(batch, promote_k, eta, generation)
            fronts = list(self.fronts())
            parents = [k for f in fronts for k in f][:pop_size]
            points = [
                (-self.archive[k][self.metric], self.archive[k]["mem"] / self.space.hi)
                for k in fronts[0]
            ]
            hv = hypervolume_2d(points, (0.01, 1.01))
            if hv_hist:
                rel = (hv - hv_hist[-1]) / max(hv_hist[-1], 1e-12)
                stale = stale + 1 if rel < hv_tolerance else 0
            hv_hist.append(hv)
            if stale >= hv_patience:
                break
        return {
            "pareto": [self.archive[k] for k in next(self.fronts())],
            "hv_hist": hv_hist,
            "screening": self.screening,
            "metric": self.metric,
        }
