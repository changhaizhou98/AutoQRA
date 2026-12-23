"""Sensitivity priors with explicit provenance and strict coverage checks."""

import json
from pathlib import Path

import numpy as np

from .config import PROJECTIONS


def _unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate JSON key")
    return obj


def _normalize(values):
    raw = np.asarray(values, dtype=np.float64)
    if raw.ndim != 1 or raw.size == 0 or not np.isfinite(raw).all():
        raise ValueError("expected a nonempty vector of finite scores")
    span = np.ptp(raw)
    if not np.isfinite(span):
        raise ValueError("sensitivity range overflow")
    if span == 0:
        return np.full_like(raw, 0.5)
    return (raw - raw.min()) / span


class Importance:
    def __init__(self, bb, lr, w_bb=0.5, w_lr=0.5, *, source="provided", rank_measured=True):
        self.I_q, self.I_r = _normalize(bb), _normalize(lr)
        if len(self.I_q) != len(self.I_r):
            raise ValueError("sensitivity vectors have different lengths")
        self.score = w_bb * self.I_q + w_lr * self.I_r
        self.source = source
        self.rank_measured = rank_measured
        self.raw_q = list(map(float, bb))
        self.raw_r = list(map(float, lr)) if rank_measured else None

    @classmethod
    def neutral(cls, n):
        return cls(np.ones(n), np.ones(n), source="uniform_prior", rank_measured=False)

    @classmethod
    def from_json(cls, path, num_layers, w_bb=0.5, w_lr=0.5):
        payload = json.loads(Path(path).read_text(), object_pairs_hook=_unique)
        if not isinstance(payload, dict):
            raise TypeError("expected a sensitivity object")
        keys = [str(i) for i in range(num_layers)]

        def require(name, expected):
            values = payload.get(name)
            if (
                not isinstance(values, dict)
                or set(values) != set(expected)
                or any(type(x) not in (float, int) or not np.isfinite(x) for x in values.values())
            ):
                raise ValueError(f"invalid or incomplete {name}")
            return [values[k] for k in expected]

        if "loss" in payload and not any(
            k in payload for k in ("backbone_metric_per_layer", "lora_metric_per_layer")
        ):
            fields = [f"{i}.{name}" for i in keys for name in PROJECTIONS]
            vector = np.asarray(require("loss", fields)).reshape(num_layers, -1).mean(axis=1)
            return cls(
                vector,
                np.ones(num_layers),
                w_bb,
                w_lr,
                source="legacy_mean_module_loss",
                rank_measured=False,
            )
        return cls(
            require("backbone_metric_per_layer", keys),
            require("lora_metric_per_layer", keys),
            w_bb,
            w_lr,
            source="provided_per_layer",
        )

    def describe(self):
        return {
            "source": self.source,
            "rank_measured": self.rank_measured,
            "raw_q": self.raw_q if self.source != "uniform_prior" else None,
            "raw_r": self.raw_r,
            "prior_q": self.I_q.tolist(),
            "prior_r": self.I_r.tolist(),
        }
