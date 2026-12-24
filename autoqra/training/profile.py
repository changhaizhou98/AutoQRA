"""Two independent sensitivity measurements from Appendix B."""

from __future__ import annotations

from contextlib import contextmanager

import numpy as np
import torch

from ..core.importance import Importance
from ..evaluation.likelihood import training_loss
from .lora import activate, fit


def spectral_energy(factors, top=8):
    """Leading energy of the mean gradient, not the mean of individual energies."""
    x, dy = zip(*factors, strict=True)
    # Thin QR preserves nonzero singular values of sum(dY^T X). Once
    # the token count is large, accumulating the dense product is cheaper.
    if sum(len(a) for a in x) < min(x[0].shape[-1], dy[0].shape[-1]):
        a = torch.linalg.qr(torch.cat(dy).float().T, mode="r").R
        b = torch.linalg.qr(torch.cat(x).float().T, mode="r").R
        g = a @ b.T
    else:
        g = x[0].new_zeros((dy[0].shape[-1], x[0].shape[-1]), dtype=torch.float32)
        for inp, grad in factors:
            g.addmm_(grad.float().T, inp.float())
    s = torch.linalg.svdvals(g / len(factors))
    return s[:top].square().sum()


@contextmanager
def gradient_factors(targets, consume):
    """Collect dL/dW = dY^T X without retaining full weight gradients."""

    def record(index):
        def forward(module, args, output):
            x = args[0].detach().reshape(-1, args[0].shape[-1])

            def backward(grad):
                consume(index, x, grad.detach().reshape(-1, grad.shape[-1]))

            output.register_hook(backward)

        return forward

    hooks = []
    try:
        for i, t in enumerate(targets):
            hooks.append(getattr(t.owner, t.name).register_forward_hook(record(i)))
        yield
    finally:
        for hook in hooks:
            hook.remove()


def fisher_residual(ev):
    """Eq. 24. Average squared per-example gradients on the frozen base."""
    iq = torch.zeros(ev.cfg.num_layers, device=ev.model.device, dtype=torch.float64)
    counts = [0] * len(ev.targets)

    def consume(index, x, dy):
        t = ev.targets[index]
        residual = t.linear.weight.float() - ev.weights.get(t, min(ev.cfg.Q)).float()
        grad = dy.float().T @ x.float()
        iq[t.layer] += (grad * residual).square().sum()
        counts[index] += 1

    # Only the activation needs gradients. All backbone parameters stay frozen.
    hook = ev.model.get_input_embeddings().register_forward_hook(
        lambda module, args, out: out.requires_grad_(True)
    )
    try:
        with gradient_factors(ev.targets, consume):
            for sample in ev.calibration:
                training_loss(ev.model, sample).backward()
    finally:
        hook.remove()
    if any(count != len(ev.calibration) for count in counts):
        raise ValueError("incomplete Fisher measurements")
    return (iq / len(ev.calibration)).cpu().numpy()


def rank_energy(ev):
    """Eqs. 25-26. Take K probe updates with disposable adapters."""
    cfg = ev.cfg
    n = cfg.num_layers
    ir = np.zeros(n)
    seen = [[] for _ in ev.targets]

    def consume(index, x, dy):
        seen[index].append((x.cpu(), dy.cpu()))

    with (
        activate(
            ev.targets,
            ev.weights,
            [16] * n,
            [min(cfg.R)] * n,
            cfg.seed,
            ev.scale,
            alpha=ev.lora_alpha,
        ) as params,
        gradient_factors(ev.targets, consume),
    ):
        fit(
            ev.model,
            params,
            ev.train,
            ev.profile_steps,
            ev.lr,
            None,
            True,
            shuffle_seed=ev.shuffle_seed,
        )
    for t, factors in zip(ev.targets, seen, strict=True):
        if len(factors) != ev.profile_steps:
            raise ValueError("incomplete gradient probe")
        device = t.linear.weight.device
        ir[t.layer] += float(spectral_energy([(x.to(device), g.to(device)) for x, g in factors]))
        factors.clear()
    return ir


def calibrate(ev):
    return Importance(
        fisher_residual(ev), rank_energy(ev), source="fisher_residual_and_gradient_spectrum"
    )
