"""Discrete search operators for AutoQRA."""

from __future__ import annotations

import math

from .neighbors import freeze


def repair_to_budget(
    q, r, enc, I_q, I_r, mem, budget_bytes, epsilon=1e-8, max_low=None, protect=None
):
    """Choose the least sensitive downgrade per byte saved. Inputs are never mutated."""
    q, r = list(q), list(r)
    size = mem.total_memory_bytes(q, r)
    cap = mem.cfg.max_avg_bits
    while (budget_bytes is not None and size > budget_bytes) or (
        cap is not None and sum(q) > cap * len(q)
    ):
        moves = []
        bits_only = cap is not None and sum(q) > cap * len(q)
        low = q.count(enc.q_min)
        for axis, (values, ladder, prior) in enumerate(((q, enc.Q, I_q), (r, enc.R, I_r))):
            if axis and bits_only:
                continue
            for i, v in enumerate(values):
                j = ladder.index(v)
                if j == 0 or (axis == 0 and j == 1 and max_low is not None and low >= max_low):
                    continue
                old = mem.layer_memory_bytes(i, q[i], r[i])
                new = ladder[j - 1]
                saved = old - mem.layer_memory_bytes(
                    i, new if axis == 0 else q[i], new if axis == 1 else r[i]
                )
                if saved > 0:
                    moves.append(
                        ((axis, i) == protect, (prior[i] + epsilon) / saved, i, axis, new, saved)
                    )
        if not moves:
            raise ValueError("no feasible downgrade for the requested budget")
        _, _, i, axis, new, saved = min(moves)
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
        self.base = self.repair([enc.q_min] * n, [enc.r_min] * n)

    def repair(self, q, r, protect=None):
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
                protect=protect,
            )
        )

    def feasible(self, key):
        return key[0].count(self.enc.q_min) <= self.max_low and self.mem.feasible(*key)

    def warm_start(self):
        return freeze(
            *warm_start_from_importance(
                self.enc,
                self.imp.I_q,
                self.imp.I_r,
                self.mem,
                self.mem.cfg.budget_bytes,
                initial=self.base,
            )
        )

    def initial(self, count):
        center = self.warm_start()
        yield center
        # Perturb a few coordinates of the budget-filled prototype.
        for _ in range(count - 1):
            q, r = map(list, center)
            for _ in range(self.rng.randint(1, max(1, math.ceil(len(q) ** 0.5)))):
                values, ladder = self.rng.choice([(q, self.enc.Q), (r, self.enc.R)])
                i = self.rng.randrange(len(q))
                j = ladder.index(values[i])
                opts = [ladder[k] for k in (j - 1, j + 1) if 0 <= k < len(ladder)]
                if opts:
                    values[i] = self.rng.choice(opts)
            yield self.repair(q, r)

    def move(self, key, gamma, *, increase=False):
        """Eq. 9 on coordinates with an available one-rung edit."""
        choices = []
        for axis, (ladder, signal) in enumerate(
            ((self.enc.Q, self.imp.I_q), (self.enc.R, self.imp.I_r))
        ):
            available = [
                i
                for i, v in enumerate(key[axis])
                if len(ladder) > 1 and (not increase or v < ladder[-1])
            ]
            if available:
                choices.append((axis, ladder, signal, available))
        if not choices:
            return key, None
        axis, ladder, signal, available = self.rng.choice(choices)
        w = [float(signal[i]) for i in available]
        peak = max(w)
        i = (
            self.rng.choices(available, [(v / peak) ** gamma for v in w], k=1)[0]
            if peak
            else self.rng.choice(available)
        )
        q, r = map(list, key)
        values = (q, r)[axis]
        idx = ladder.index(values[i])
        moves = [idx + 1] if increase else [j for j in (idx - 1, idx + 1) if 0 <= j < len(ladder)]
        values[i] = ladder[self.rng.choice(moves)]
        return freeze(q, r), (axis, i)

    def offspring(self, parent, gamma):
        """One sensitivity-guided mutation or a compensated upward edit."""
        coupled = self.rng.random() < 0.5
        raw, coord = self.move(parent, gamma, increase=coupled)
        if coord is None:
            raw, _ = self.move(parent, gamma)
        # The coupled edit is paid for by global downgrades. The upward
        # coordinate is undone only if no compensating changes remain.
        return self.repair(*raw, protect=coord if coupled else None)


def warm_start_from_importance(enc, I_q, I_r, mem=None, budget_bytes=None, *, initial=None):
    """Eq. 6. Greedily buy adjacent upgrades under both hard constraints.

    The paper leaves the shaping functions open. Each next ordinal step
    receives diminishing marginal value, scaled by its exact byte increment.
    """
    if mem is None:
        # Shape-only helper. The actual search always provides memory accounting.
        return (
            [enc.round_Q(enc.q_min + (enc.q_max - enc.q_min) * v) for v in I_q],
            [enc.round_R(enc.r_min + (enc.r_max - enc.r_min) * v) for v in I_r],
        )
    n = mem.cfg.num_layers
    q, r = map(list, initial or ([enc.q_min] * n, [enc.r_min] * n))
    size = mem.total_memory_bytes(q, r)
    cap = mem.cfg.max_avg_bits
    if budget_bytes is None:
        budget_bytes = mem.cfg.budget_bytes
    if budget_bytes is not None and size > budget_bytes:
        raise ValueError("minimum allocation exceeds budget")
    while True:
        best = None
        for axis, (arr, ladder, prior) in enumerate(((q, enc.Q, I_q), (r, enc.R, I_r))):
            for i, val in enumerate(arr):
                j = ladder.index(val) + 1
                if j == len(ladder):
                    continue
                nxt = ladder[j]
                if axis == 0 and cap is not None and sum(q) + nxt - val > cap * n:
                    continue
                extra = mem.layer_memory_bytes(
                    i, nxt if axis == 0 else q[i], nxt if axis == 1 else r[i]
                ) - mem.layer_memory_bytes(i, q[i], r[i])
                if budget_bytes is not None and size + extra > budget_bytes:
                    continue
                benefit = (float(prior[i]) + 1e-8) / (j * max(1, extra))
                move = (-benefit, i, axis, nxt, extra)
                if best is None or move < best:
                    best = move
        if best is None:
            return q, r
        _, i, axis, nxt, extra = best
        (q, r)[axis][i] = nxt
        size += extra
