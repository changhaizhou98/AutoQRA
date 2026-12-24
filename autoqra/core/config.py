"""Search space and the shapes of supported decoder blocks."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

PROJECTIONS = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
)


@dataclass(frozen=True)
class Preset:
    model: str
    revision: str | None
    layers: int
    hidden: int
    query: int
    kv: int
    intermediate: int

    def counts(self):
        h, q, k, m = self.hidden, self.query, self.kv, self.intermediate
        return h * (2 * q + 2 * k + 3 * m), 7 * h + 2 * q + 2 * k + 3 * m


PRESETS = {
    "qwen2.5-0.5b": Preset(
        "Qwen/Qwen2.5-0.5B-Instruct",
        "7ae557604adf67be50417f59c2c2f167def9a775",
        24,
        896,
        896,
        128,
        4864,
    ),
    "qwen3-4b": Preset(
        "Qwen/Qwen3-4B", "1cfa9a7208912126459214e8b04321603b3df60c", 36, 2560, 4096, 1024, 9728
    ),
    "llama3.1-8b": Preset("meta-llama/Llama-3.1-8B", None, 32, 4096, 4096, 1024, 14336),
}


@dataclass
class AutoQRAConfig:
    """The legacy layer_param_bytes field counts weights, independent of precision."""

    num_layers: int
    Q: list[int]
    R: list[int]
    lora_precision_bits: int = 16
    layer_param_bytes: list[int] | None = None
    lora_params_per_rank: list[int] | None = None
    seed: int = 42
    budget_bytes: float | None = None
    base_model_id: str | None = None
    group_size: int = 128
    max_avg_bits: float | None = None

    def __post_init__(self):
        if self.num_layers <= 0 or self.group_size <= 0 or self.lora_precision_bits <= 0:
            raise ValueError("layers, group size and adapter precision must be positive")
        enc = ConfigEncoding(self.Q, self.R)
        self.Q, self.R = enc.Q, enc.R
        if self.max_avg_bits is not None and (
            not isfinite(self.max_avg_bits) or self.max_avg_bits < min(self.Q)
        ):
            raise ValueError("max_avg_bits cannot be below the smallest precision")
        if self.budget_bytes is not None and (
            not isfinite(self.budget_bytes) or self.budget_bytes <= 0
        ):
            raise ValueError("budget_bytes must be finite and positive")
        if (self.layer_param_bytes is None) != (self.lora_params_per_rank is None):
            raise ValueError("supply both weight counts and LoRA counts")
        for values in (self.layer_param_bytes, self.lora_params_per_rank):
            if values is not None and (
                len(values) != self.num_layers
                or any(not isinstance(v, int) or v <= 0 for v in values)
            ):
                raise ValueError("expected a positive integer count per block")


class ConfigEncoding:
    def __init__(self, Q, R):
        for values in (Q, R):
            if (
                not values
                or len(set(values)) != len(values)
                or any(type(v) is not int or v <= 0 for v in values)
            ):
                raise ValueError("ladders must contain distinct positive integers")
        self.Q, self.R = sorted(Q), sorted(R)
        self.q_min, self.q_max = self.Q[0], self.Q[-1]
        self.r_min, self.r_max = self.R[0], self.R[-1]

    def s_q(self, q):
        return (q - self.q_min) / max(1, self.q_max - self.q_min)

    def s_r(self, r):
        return (r - self.r_min) / max(1, self.r_max - self.r_min)

    def round_Q(self, v):
        return min(self.Q, key=lambda x: abs(x - v))

    def round_R(self, v):
        return min(self.R, key=lambda x: abs(x - v))

    def ordinal(self, q, r):
        return [self.Q.index(v) for v in q] + [self.R.index(v) for v in r]
