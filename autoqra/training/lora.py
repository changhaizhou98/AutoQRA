"""Run short LoRA updates on frozen, quantized projections."""

from __future__ import annotations

import math
import random
from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256

import torch
import torch.nn.functional as F
from torch import nn

from ..evaluation.likelihood import training_loss


class Adapted(nn.Module):
    def __init__(self, weight, bias, rank, seed, scale):
        super().__init__()
        self.register_buffer("weight", weight)
        self.register_buffer("bias", bias)
        self.scale = scale
        out_dim, in_dim = weight.shape
        # Reset the private stream per projection so changing an earlier rank
        # cannot change an unrelated projection's initialization.
        gen = torch.Generator(device=weight.device).manual_seed(seed)
        self.A = nn.Parameter(torch.empty(rank, in_dim, device=weight.device, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5), generator=gen)
        self.B = nn.Parameter(torch.zeros(out_dim, rank, device=weight.device, dtype=torch.float32))

    def forward(self, x):
        base = F.linear(x, self.weight, self.bias)
        update = F.linear(F.linear(x.float(), self.A), self.B)
        return base + (self.scale * update).to(base.dtype)


@dataclass
class Checkpoint:
    steps: int
    adapters: list[torch.Tensor]
    optimizer: dict | None
    losses: list[float]

    def fingerprint(self):
        digest = sha256()
        for x in self.adapters:
            digest.update(str(tuple(x.shape)).encode())
            digest.update(x.contiguous().numpy().tobytes())
        return digest.hexdigest()


def _on_cpu(x):
    if isinstance(x, torch.Tensor):
        return x.detach().to("cpu", copy=True)
    if isinstance(x, dict):
        return {k: _on_cpu(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_on_cpu(v) for v in x]
    return x


@contextmanager
def activate(targets, weights, q, r, seed, scale, state=None, *, alpha=None):
    params = []
    try:
        for i, target in enumerate(targets):
            layer = target.layer
            module = Adapted(
                weights.get(target, q[layer]),
                target.linear.bias,
                r[layer],
                seed + i,
                scale if alpha is None else alpha / r[layer],
            )
            target.install(module)
            params.extend([module.A, module.B])
        if state is not None:
            with torch.no_grad():
                for parameter, value in zip(params, state.adapters, strict=True):
                    parameter.copy_(value)
        yield params
    finally:
        for target in targets:
            target.install(target.linear)


def fit(model, params, examples, steps, lr, previous, final, *, batch_size=1, shuffle_seed=None):
    """A promotion restores the exact parameters, Adam moments and example cursor."""
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    start = 0
    losses = []
    if previous is not None:
        if previous.optimizer is None or previous.steps >= steps:
            raise ValueError("expected a resumable checkpoint below the requested step")
        optimizer.load_state_dict(previous.optimizer)
        losses = list(previous.losses)
        start = previous.steps
    # The frozen backbone stays in eval mode. Adapters have no dropout.
    model.eval()
    if batch_size < 1 or not examples:
        raise ValueError("empty batch or dataset")
    batches = math.ceil(len(examples) / batch_size)
    order = list(range(len(examples)))
    for step in range(start, steps):
        epoch, offset = divmod(step, batches)
        if shuffle_seed is not None and (step == start or offset == 0):
            order = list(range(len(examples)))
            random.Random(shuffle_seed + epoch).shuffle(order)
        batch = [examples[i] for i in order[offset * batch_size : (offset + 1) * batch_size]]
        tokens = sum(len(sample[1]) for sample in batch)
        optimizer.zero_grad(set_to_none=True)
        # Accumulate a token-weighted mean without padding or materializing
        # a full batch of vocabulary logits. Keep a short last batch.
        loss = 0.0
        for sample in batch:
            part = training_loss(model, sample) * (len(sample[1]) / tokens)
            if not torch.isfinite(part):
                raise FloatingPointError("nonfinite training loss")
            part.backward()
            loss += float(part.detach())
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        if step == 0 and float(norm) == 0:
            raise RuntimeError("zero adapter gradient at the first update")
        optimizer.step()
        losses.append(loss)
    values = _on_cpu(params)
    if not all(torch.isfinite(v).all() for v in values):
        raise FloatingPointError("nonfinite trained adapter")
    if not any(torch.count_nonzero(v) for v in values[1::2]):
        raise RuntimeError("no adapter update")
    return Checkpoint(steps, values, None if final else _on_cpu(optimizer.state_dict()), losses)
