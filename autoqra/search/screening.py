"""Paired Huber regression is used for promotion decisions only."""

import math

import numpy as np


def _features(row, enc):
    return [row["plow"], math.log(row["mem"]), *enc.ordinal(row["q"], row["r"])]


def _huber(x, y, candidates):
    # Iteratively reweighted ridge regression with an unpenalized intercept.
    mean = x.mean(axis=0)
    std = x.std(axis=0)
    std[std < 1e-8] = 1

    def design(a):
        return np.column_stack((np.ones(len(a)), (a - mean) / std))

    train = design(x)
    reg = np.eye(train.shape[1]) * 0.1
    reg[0, 0] = 0
    weights = np.ones(len(y))
    for _ in range(12):
        lhs = train.T * weights
        coef = np.linalg.solve(lhs @ train + reg, lhs @ y)
        residual = np.abs(train @ coef - y)
        weights = np.minimum(1, 0.1 / np.maximum(residual, 1e-10))
    return design(candidates) @ coef


def promote(rows, pairs, enc, k):
    scores = [row["plow"] for row in rows]
    method = "measured_low"
    if len(pairs) >= 4 and np.ptp([y for _, y in pairs]) > 0:
        scores = _huber(
            np.array([_features(row, enc) for row, _ in pairs]),
            np.array([y for _, y in pairs]),
            np.array([_features(row, enc) for row in rows]),
        )
        method = "paired_huber"
    order = sorted(range(len(rows)), key=lambda i: (-scores[i], rows[i]["mem"]))
    return order[:k], method
