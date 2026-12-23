"""Sensitivity-guided proposals and deterministic memory repair."""

from __future__ import annotations

import math

import numpy as np

from .neighbors import freeze


def warm_start_from_importance(enc, I_q, I_r):
    q = [enc.round_Q(enc.q_min + (enc.q_max - enc.q_min) * v) for v in I_q]
    r = [enc.round_R(enc.r_min + (enc.r_max - enc.r_min) * v) for v in I_r]
    return q, r


def repair_to_budget(q, r, enc, I_q, I_r, mem, budget_bytes, epsilon=1e-8, max_low=None):
    """Downgrade the coordinate with least sensitivity per byte saved."""
    q, r = list(q), list(r)
    size = mem.total_memory_bytes(q, r)
    while budget_bytes is not None and size > budget_bytes:
        moves = []
        low = q.count(enc.q_min)
        for axis, (values, ladder, prior) in enumerate(((q, enc.Q, I_q), (r, enc.R, I_r))):
            for i, v in enumerate(values):
                j = ladder.index(v)
                if not j or (axis == 0 and j == 1 and max_low is not None and low >= max_low):
                    continue
                old = mem.layer_memory_bytes(i, q[i], r[i])
                new = ladder[j - 1]
                cost = mem.layer_memory_bytes(
                    i, new if axis == 0 else q[i], new if axis == 1 else r[i]
                )
                saved = old - cost
                if saved > 0:
                    moves.append(((prior[i] + epsilon) / saved, i, axis, new, saved))
        if not moves:
            raise ValueError("no feasible downgrade for the requested budget")
        _, i, axis, new, saved = min(moves)
        (q, r)[axis][i] = new
        size -= saved
    return q, r


class Space:
    def __init__(self, enc, imp, mem, rng, max_lowbit_fraction=1.0):
        self.enc, self.imp, self.mem, self.rng = enc, imp, mem, rng
        n = mem.cfg.num_layers
        if not 0 <= max_lowbit_fraction <= 1 or len(imp.I_q) != n:
            raise ValueError("invalid low-bit fraction or prior depth")
        self.max_low = math.floor(n * max_lowbit_fraction)
        if self.max_low < n and len(enc.Q) == 1:
            raise ValueError("low-bit fraction incompatible with a single bit width")
        self.lo, self.hi = mem.bounds()
        if mem.cfg.budget_bytes is not None and mem.cfg.budget_bytes < self.lo:
            raise ValueError(f"budget below the minimum of {self.lo} bytes")

    def repair(self, q, r):
        q = list(q)
        low = [i for i, v in enumerate(q) if v == self.enc.q_min]
        for i in sorted(low, key=lambda i: -self.imp.I_q[i])[: max(0, len(low) - self.max_low)]:
            q[i] = self.enc.Q[1]
        return freeze(
            *repair_to_budget(
                q,
                r,
                self.enc,
                self.imp.I_q,
                self.imp.I_r,
                self.mem,
                self.mem.cfg.budget_bytes,
                max_low=self.max_low,
            )
        )

    def warm_start(self):
        return self.repair(*warm_start_from_importance(self.enc, self.imp.I_q, self.imp.I_r))

    def offspring(self, parents, gamma):
        rng = self.rng
        a, b = rng.choices(parents, k=2)
        q, r = ([rng.choice(pair) for pair in zip(x, y)] for x, y in zip(a, b))
        # Randomness only proposes allocations. No model observations enter here.
        coupled = self.mem.cfg.budget_bytes is not None and rng.random() < 0.3
        for _ in range(rng.randint(1, min(4, 2 * len(q)))):
            values, ladder, prior = rng.choice(
                [(q, self.enc.Q, self.imp.I_q), (r, self.enc.R, self.imp.I_r)]
            )
            weights = np.maximum(prior, 1e-8) ** gamma
            i = rng.choices(range(len(values)), weights=weights, k=1)[0]
            idx = ladder.index(values[i])
            if rng.random() < 0.2:
                values[i] = rng.choice(ladder)
            elif coupled and idx + 1 < len(ladder):
                values[i] = ladder[idx + 1]
            else:
                moves = [j for j in (idx - 1, idx + 1) if 0 <= j < len(ladder)]
                if moves:
                    values[i] = ladder[rng.choice(moves)]
        return self.repair(q, r)
