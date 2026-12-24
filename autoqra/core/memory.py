"""Analytical storage for the searched matrices, not allocator or training memory."""

from math import ceil

from .config import PRESETS


class MemoryModel:
    def __init__(self, cfg, block_size=None, meta_precision_bits=16):
        self.cfg = cfg
        self.block_size = cfg.group_size if block_size is None else block_size
        self.meta_precision_bits = meta_precision_bits
        if self.block_size <= 0 or meta_precision_bits <= 0:
            raise ValueError("invalid quantization metadata")
        # Shape-only Python examples use repeated Qwen2.5 0.5B blocks.
        # Real searches always replace these counts from the loaded model.
        w, a = PRESETS["qwen2.5-0.5b"].counts()
        self.layer_params = cfg.layer_param_bytes or [w] * cfg.num_layers
        self.lora_params_per_rank = cfg.lora_params_per_rank or [a] * cfg.num_layers

    def layer_memory_bytes(self, layer, q, r):
        if type(q) is not int or type(r) is not int or q not in self.cfg.Q or r not in self.cfg.R:
            raise ValueError("allocation outside the search space")
        weights = self.layer_params[layer]
        meta_bits = 0 if q >= 16 else ceil(weights / self.block_size) * 2 * self.meta_precision_bits
        adapter_bits = self.lora_params_per_rank[layer] * r * self.cfg.lora_precision_bits
        return ceil(weights * q / 8) + ceil(adapter_bits / 8) + ceil(meta_bits / 8)

    def total_memory_bytes(self, q, r):
        if len(q) != self.cfg.num_layers or len(r) != self.cfg.num_layers:
            raise ValueError("expected one bit width and rank per block")
        return sum(self.layer_memory_bytes(i, b, t) for i, (b, t) in enumerate(zip(q, r)))

    def feasible(self, q, r):
        size = self.total_memory_bytes(q, r)
        return (self.cfg.budget_bytes is None or size <= self.cfg.budget_bytes) and (
            self.cfg.max_avg_bits is None or sum(q) <= self.cfg.max_avg_bits * len(q)
        )

    def bounds(self):
        # 16-bit entries omit metadata. Take true extrema, including small groups.
        cfg = self.cfg
        rows = [
            [self.layer_memory_bytes(i, b, t) for b in cfg.Q for t in cfg.R]
            for i in range(cfg.num_layers)
        ]
        return sum(map(min, rows)), sum(map(max, rows))
