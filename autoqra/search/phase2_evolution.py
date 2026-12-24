"""NSGA-II survival on measured configurations. Resource proxies stay separate."""

from __future__ import annotations

import logging
import math
import random

import numpy as np

from ..core.config import ConfigEncoding
from ..core.memory import MemoryModel
from ..core.pareto import crowding_distance, hypervolume_2d, non_dominated_sort
from ..evaluation.proxy import ProxyEvaluator
from .neighbors import adjacent, freeze
from .operators import Space
from .screening import screen


def summary(row):
    return {k: v for k, v in row.items() if k not in ("validation", "train_losses")}


class PhaseIEvolution:
    def __init__(
        self,
        cfg,
        imp,
        evaluator=None,
        *,
        max_lowbit_fraction=1.0,
        target_avg_bits=None,
        search_seed=None,
        pairs=None,
        min_pairs=None,
    ):
        self.cfg = cfg
        self.enc = ConfigEncoding(cfg.Q, cfg.R)
        self.mem = MemoryModel(cfg)
        seed = cfg.seed if search_seed is None else search_seed
        self.space = Space(self.enc, imp, self.mem, random.Random(seed), max_lowbit_fraction)
        self.evaluator = evaluator
        self.metric = "phigh" if evaluator is not None else "proxy_score"
        if evaluator is None:
            self.proxy = ProxyEvaluator(cfg, imp, self.mem, self.enc, target_avg_bits)
        elif target_avg_bits is not None:
            raise ValueError("target_avg_bits is a proxy-only option")
        self.archive = {}
        self.seen = set()
        self.screening = []
        self.parents = []
        self.fitness = {}
        self.gamma = 1.5
        self.pairs = {step: list(rows) for step, rows in (pairs or {}).items()}
        self.min_pairs = 2 * cfg.num_layers + 3 if min_pairs is None else min_pairs
        if self.min_pairs < 2:
            raise ValueError("min_pairs must be at least two")

    def assess(self, key, stage):
        if key in self.archive or not self.space.feasible(key):
            raise ValueError("duplicate or infeasible final allocation")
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
        if not math.isfinite(row[self.metric]) or row["mem"] != self.mem.total_memory_bytes(*key):
            raise ValueError("invalid measurement")
        self.archive[key] = summary(row)
        return self.archive[key]

    def evaluate_batch(self, batch, promote_k, eta, generation):
        if self.evaluator is not None:
            screening = {}
            ladder = self.evaluator.steps
            for rung, step in enumerate(ladder[:-1]):
                rows = [self.evaluator.measure(k, step, "screen") for k in batch]
                keep = (
                    promote_k
                    if rung == len(ladder) - 2
                    else max(promote_k, math.ceil(len(batch) / eta))
                )
                keep = min(keep, len(rows))
                screening[step] = rows
                survivors, method, details = screen(
                    rows, self.pairs.get(step, []), self.enc, keep, self.min_pairs
                )
                self.screening.append(
                    dict(
                        generation=generation,
                        steps=step,
                        method=method,
                        promoted=[i in survivors for i in range(len(rows))],
                        **details,
                    )
                )
                for i, key in enumerate(batch):
                    if i not in survivors:
                        self.evaluator.discard(key)
                batch = [batch[i] for i in survivors]
        for key in batch:
            self.assess(key, "evolution")
        if self.evaluator is not None:
            for step, rows in screening.items():
                pairs = self.pairs.setdefault(step, [])
                for row in rows:
                    key = freeze(row["q"], row["r"])
                    if key in self.archive:
                        pairs.append((summary(row), self.archive[key]["phigh"]))
        return batch

    def fronts(self, population=None):
        keys = list(self.archive if population is None else population)
        points = [(-self.archive[k][self.metric], self.archive[k]["mem"]) for k in keys]
        for rank, front in enumerate(non_dominated_sort(points)):
            distance = crowding_distance(points, front)
            if population is not None:
                for i in front:
                    self.fitness[keys[i]] = (rank, -distance[i])
            yield [keys[i] for i in sorted(front, key=lambda i: (-distance[i], points[i]))]

    def _select(self, parents):
        if len(parents) < 2:
            return parents[0]
        a, b = self.space.rng.sample(parents, 2)
        return min((a, b), key=lambda k: self.fitness[k])

    def _batch(self, parents, count, gamma):
        batch = []

        def add(key):
            if key not in self.seen:
                self.seen.add(key)
                batch.append(key)

        first = not parents
        if first:
            for key in self.space.initial(count):
                add(key)
            parents = batch.copy()
        for _ in range(count * 16):
            if len(batch) >= count:
                break
            parent = self.space.rng.choice(parents) if first else self._select(parents)
            add(self.space.offspring(parent, gamma))
        # Concentrated priors and a small parent set can repeatedly propose
        # the same edits. Expand adjacent steps through known configurations
        # until the requested batch is full or the reachable set is exhausted.
        pending = list(parents)
        queued = set(parents)
        for center in pending:
            if len(batch) >= count:
                break
            for raw in adjacent(center, self.enc):
                key = self.space.repair(*raw)
                if key in queued:
                    continue
                queued.add(key)
                pending.append(key)
                add(key)
                if len(batch) >= count:
                    break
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
        offspring_size=None,
        low_trials=None,
    ):
        if not 1 <= promote_k <= pop_size or generations < 1 or not gamma > 0 or not eta > 1:
            raise ValueError("invalid population, promotion count, generations, gamma or eta")
        if (
            hv_patience < 1
            or not hv_tolerance >= 0
            or not np.isfinite([gamma, eta, hv_tolerance]).all()
        ):
            raise ValueError("invalid evolution settings")
        if offspring_size is not None and offspring_size < 1:
            raise ValueError("offspring size must be positive")
        self.gamma = gamma
        hv_hist, trace = [], []
        reference = None
        stale = 0
        initial = pop_size if low_trials is None else low_trials
        if initial < promote_k:
            raise ValueError("low_trials must cover promoted candidates")
        children = offspring_size or initial
        if self.evaluator is not None:
            pairs = min((len(self.pairs.get(t, [])) for t in self.evaluator.steps[:-1]), default=0)
            if pairs + promote_k * (generations - 1) < self.min_pairs:
                logging.getLogger(__name__).warning(
                    "At most %d pairs before the last generation, below min_pairs=%d. "
                    "Ranking will use measured lower-rung scores. Use --pairs_from for prior measurements.",
                    pairs + promote_k * (generations - 1),
                    self.min_pairs,
                )
        rounds = generations
        for generation in range(rounds):
            count = initial if generation == 0 else children
            batch = self._batch(self.parents, count, gamma)
            if not batch:
                break
            survivors = self.evaluate_batch(batch, promote_k, eta, generation)
            # NSGA-II uses parents + the newly measured offspring. The full
            # archive remains available for the final frontier and the GP.
            fronts = list(self.fronts([*self.parents, *survivors]))
            self.parents = [k for front in fronts for k in front][:pop_size]
            # Keep a fixed worse reference and the original two objectives
            # throughout the run, including when P is negative validation NLL.
            front = [self.archive[k] for k in next(self.fronts())]
            points = [(-row[self.metric], row["mem"]) for row in front]
            if reference is None:
                worst = max(x for x, _ in points)
                reference = (max(0.0, worst) + 0.01, 1.01 * self.space.hi)
            hv = hypervolume_2d(points, reference)
            if hv_hist:
                rel = (hv - hv_hist[-1]) / (hv_hist[-1] + 1e-12)
                stale = stale + 1 if rel < hv_tolerance else 0
            hv_hist.append(hv)
            trace.append(
                {
                    "generation": generation,
                    "proposed": len(batch),
                    "measured": len(survivors),
                    "population": len(self.parents),
                }
            )
            if stale >= hv_patience:
                break
        return {
            "pareto": [self.archive[k] for k in next(self.fronts())],
            "hv_hist": hv_hist,
            "hv_reference": list(reference),
            "generations": trace,
            "screening": self.screening,
            "metric": self.metric,
        }


# Compatibility with the original public package.
PhaseIIEvolution = PhaseIEvolution
