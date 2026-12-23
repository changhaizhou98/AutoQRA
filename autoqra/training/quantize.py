"""Quantize frozen projections. Dense reconstruction keeps the reference path portable."""

from __future__ import annotations

from dataclasses import dataclass, replace

import torch
from torch import nn

from ..core.config import PROJECTIONS


@dataclass(frozen=True)
class Target:
    layer: int
    path: str
    owner: nn.Module
    name: str
    linear: nn.Linear

    def install(self, module):
        setattr(self.owner, self.name, module)


def inspect_blocks(model, cfg):
    layers = model.model.layers
    if len(layers) != cfg.num_layers:
        raise ValueError("num_layers and decoder depth disagree")
    targets, weight_counts, rank_counts = [], [], []
    seen = set()
    for idx, block in enumerate(layers):
        weights = per_rank = 0
        for path in PROJECTIONS:
            parent, name = path.rsplit(".", 1)
            owner = block.get_submodule(parent)
            linear = getattr(owner, name)
            if not isinstance(linear, nn.Linear) or id(linear.weight) in seen:
                raise ValueError("expected distinct dense decoder projections")
            seen.add(id(linear.weight))
            if linear.in_features % cfg.group_size:
                raise ValueError(f"group_size must divide the input width of {path}")
            if max(cfg.R) > min(linear.weight.shape):
                raise ValueError(f"LoRA rank exceeds a dimension of {path}")
            weights += linear.weight.numel()
            per_rank += sum(linear.weight.shape)
            targets.append(Target(idx, path, owner, name, linear))
        weight_counts.append(weights)
        rank_counts.append(per_rank)
    return targets, replace(cfg, layer_param_bytes=weight_counts, lora_params_per_rank=rank_counts)


@torch.no_grad()
def quantize(weight, bits, group_size, backend):
    """Return codes and metadata. Use 16 as a full-precision reference."""
    if backend not in ("hqq", "rtn") or bits not in (2, 3, 4, 5, 6, 8, 16):
        raise ValueError("use hqq or rtn with 2, 3, 4, 5, 6, 8, or 16 bits")
    if bits == 16:
        return weight.detach(), None
    if weight.shape[-1] % group_size:
        raise ValueError("group_size must divide the input dimension")
    if backend == "hqq":
        from hqq.core.quantize import Quantizer

        if (weight.numel() // group_size) % {2: 4, 4: 2}.get(bits, 1):
            raise ValueError("group count is incompatible with HQQ packing")
        codes, meta = Quantizer.quantize(
            weight.detach(),
            nbits=bits,
            group_size=group_size,
            axis=1,
            optimize=True,
            bitpack=True,
            device=str(weight.device),
            compute_dtype=weight.dtype,
        )
        meta["compute_dtype"] = torch.float32
        return codes, meta
    x = weight.float().reshape(-1, group_size)
    low, high = torch.aminmax(x, dim=1, keepdim=True)
    levels = 2**bits - 1
    scale = (high - low) / levels
    scale = torch.where(scale == 0, torch.ones_like(scale), scale)
    codes = ((x - low) / scale).round_().clamp_(0, levels).to(torch.uint8)
    return codes, {"offset": low, "scale": scale, "shape": weight.shape}


@torch.no_grad()
def reconstruct(codes, meta, dtype):
    if meta is None:
        return codes
    if "offset" in meta:
        out = (codes.float() * meta["scale"] + meta["offset"]).view(meta["shape"])
    else:
        from hqq.core.quantize import Quantizer

        out = Quantizer.dequantize(codes, meta)
    return out.to(dtype)


class Weights:
    """Only frozen quantization results are reusable across allocations in one run."""

    def __init__(self, group_size, backend):
        self.group_size, self.backend = group_size, backend
        self.codes = {}

    def get(self, target, bits):
        k = (target.layer, target.path, bits)
        w = target.linear.weight
        if k not in self.codes:
            self.codes[k] = quantize(w, bits, self.group_size, self.backend)
        return reconstruct(*self.codes[k], w.dtype)
