"""Deterministic resource coverage for cheap checks of search mechanics."""

import numpy as np


class ProxyEvaluator:
    def __init__(self, cfg, importance, mem, enc, target_avg_bits=None):
        self.cfg, self.imp, self.mem, self.enc = cfg, importance, mem, enc
        self.target = target_avg_bits

    def evaluate(self, q, r, budget_bytes=None):
        size = self.mem.total_memory_bytes(q, r)

        def coverage(weights, values, normalize):
            if not weights.any():
                raise ValueError("empty sensitivity mass")
            return np.average(list(map(normalize, values)), weights=weights)

        score = (
            coverage(self.imp.I_q, q, self.enc.s_q) + coverage(self.imp.I_r, r, self.enc.s_r)
        ) / 2
        if self.target is not None:
            score *= np.exp(-0.5 * (np.mean(q) - self.target) ** 2)
        if budget_bytes is not None and size > budget_bytes:
            raise ValueError("infeasible candidate")
        return float(score), size
