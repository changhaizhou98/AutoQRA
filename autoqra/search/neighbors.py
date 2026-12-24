"""Discrete neighborhoods in bit and rank ladder indices."""

from __future__ import annotations


def freeze(q, r):
    return tuple(q), tuple(r)


def atomic_distance(q1, r1, q2, r2, enc):
    return sum(abs(a - b) for a, b in zip(enc.ordinal(q1, r1), enc.ordinal(q2, r2), strict=True))


def adjacent(key, enc):
    for axis, ladder in enumerate((enc.Q, enc.R)):
        for i, val in enumerate(key[axis]):
            idx = ladder.index(val)
            for j in (idx - 1, idx + 1):
                if 0 <= j < len(ladder):
                    q, r = map(list, key)
                    (q, r)[axis][i] = ladder[j]
                    yield freeze(q, r)


def generate_k_nearest_atomic_neighbors(q, r, enc, k=5):
    from itertools import islice

    return [(list(a), list(b)) for a, b in islice(adjacent(freeze(q, r), enc), k)]


def neighborhood(center, radius, space, gamma, samples):
    """Enumerate small atomic balls. Subsample larger balls before repair."""
    seen = {center}
    frontier = {center}
    for _ in range(radius):
        following = set()
        for node in sorted(frontier):
            for move in adjacent(node, space.enc):
                if move in seen:
                    continue
                seen.add(move)
                following.add(move)
                if len(seen) > samples + 1:
                    break
            if len(seen) > samples + 1:
                break
        if len(seen) > samples + 1:
            break
        frontier = following
    if len(seen) <= samples + 1:
        return sorted(seen - {center})
    pool = {}
    for _ in range(samples * 10):
        raw = center
        for _ in range(space.rng.randint(1, radius)):
            raw, _ = space.move(raw, gamma)
        if raw != center:
            pool[raw] = None
        if len(pool) == samples:
            break
    return list(pool)
