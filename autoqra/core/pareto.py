"""Constrained NSGA-II and two-dimensional dominated hypervolume."""

from __future__ import annotations


def non_dominated_sort_constrained(
    points: list[tuple[float, float]],
    feasible: list[bool],
    violations: list[float] | None = None,
) -> list[list[int]]:
    """Constrained NSGA-II fast non-dominated sorting for 2D minimization.

    Domination rules (Deb et al., 2002):
      1. A feasible solution always dominates an infeasible one.
      2. Among feasible solutions: standard Pareto dominance applies.
      3. Two infeasible proposals are ordered by their violation when known.

    Parameters
    ----------
    points : list[tuple[float, float]]
        Two-dimensional objective vectors (both objectives minimized).
    feasible : list[bool]
        Feasibility indicator for each candidate.
    violations : list[float] | None
        Optional amount by which each candidate exceeds the constraint.

    Returns
    -------
    fronts : list[list[int]]
        List of Pareto fronts, each front being a list of indices.
    """
    n = len(points)
    if len(feasible) != n:
        raise ValueError("one feasibility flag per point is required")
    if violations is not None and len(violations) != n:
        raise ValueError("one constraint violation per point is required")
    S: list[list[int]] = [[] for _ in range(n)]
    n_dom = [0] * n
    fronts: list[list[int]] = [[]]

    def dominates(p: int, q: int) -> bool:
        p_feasible, q_feasible = feasible[p], feasible[q]
        if p_feasible and not q_feasible:
            return True
        if not p_feasible and q_feasible:
            return False
        if not p_feasible and violations is not None:
            return violations[p] < violations[q]
        better_or_eq = points[p][0] <= points[q][0] and points[p][1] <= points[q][1]
        strictly_better = points[p][0] < points[q][0] or points[p][1] < points[q][1]
        return better_or_eq and strictly_better

    for p in range(n):
        for q in range(n):
            if p == q:
                continue
            if dominates(p, q):
                S[p].append(q)
            elif dominates(q, p):
                n_dom[p] += 1
        if n_dom[p] == 0:
            fronts[0].append(p)

    i = 0
    while fronts[i]:
        next_front: list[int] = []
        for p in fronts[i]:
            for q in S[p]:
                n_dom[q] -= 1
                if n_dom[q] == 0:
                    next_front.append(q)
        i += 1
        fronts.append(next_front)
    fronts.pop()
    return fronts


def non_dominated_sort(
    points: list[tuple[float, float]],
) -> list[list[int]]:
    """Unconstrained NSGA-II sorting (all candidates treated as feasible)."""
    return non_dominated_sort_constrained(points, [True] * len(points))


def crowding_distance(points: list[tuple[float, float]], indices: list[int]) -> dict[int, float]:
    """Crowding distance assignment for 2D minimization.

    Boundary points receive infinite distance to preserve diversity at the
    extremes of each objective.
    """
    if not indices:
        return {}

    d = {i: 0.0 for i in indices}
    for m in range(2):
        sorted_idx = sorted(indices, key=lambda i: points[i][m])
        vmin = points[sorted_idx[0]][m]
        vmax = points[sorted_idx[-1]][m]
        if vmax == vmin:
            continue
        d[sorted_idx[0]] = d[sorted_idx[-1]] = float("inf")
        denom = vmax - vmin

        for j in range(1, len(sorted_idx) - 1):
            prev_v = points[sorted_idx[j - 1]][m]
            next_v = points[sorted_idx[j + 1]][m]
            d[sorted_idx[j]] += (next_v - prev_v) / denom
    return d


def hypervolume_2d(
    pareto_points: list[tuple[float, float]],
    ref: tuple[float, float],
) -> float:
    """Area of the union of rectangles between points and a worse reference."""
    area, last_y = 0.0, ref[1]
    for x, y in sorted(pareto_points):
        if x < ref[0] and y < last_y:
            area += (ref[0] - x) * (last_y - y)
            last_y = y
    return area
