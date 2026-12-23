"""Fisher-weighted residuals and leading gradient energy, Appendix B."""

from __future__ import annotations

import numpy as np
import torch

from ..core.importance import Importance
from .lora import activate, fit


def spectral_energy(factors, top=8):
    # G = sum(dY^T X) / K. Orthogonal factors preserve its singular values.
    # Economy QR avoids an SVD on the full output-by-input matrix.
    x, dy = zip(*factors)
    a = torch.linalg.qr(torch.cat(dy).float().T, mode="r").R
    b = torch.linalg.qr(torch.cat(x).float().T, mode="r").R
    s = torch.linalg.svdvals((a @ b.T) / len(factors))
    return s[:top].square().sum()


def calibrate(ev):
    cfg = ev.cfg
    n, k = cfg.num_layers, ev.profile_steps
    iq = np.zeros(n)
    ir = np.zeros(n)
    seen = [[] for _ in ev.targets]

    def record(index):
        def forward(module, args, output):
            x = args[0].detach().reshape(-1, args[0].shape[-1])

            def backward(grad):
                seen[index].append((x, grad.detach().reshape(-1, grad.shape[-1])))

            output.register_hook(backward)

        return forward

    # Probe on the unquantized backbone with disposable low-rank adapters.
    with activate(ev.targets, ev.weights, [16] * n, [min(cfg.R)] * n, cfg.seed, ev.scale) as params:
        hooks = [
            getattr(t.owner, t.name).register_forward_hook(record(i))
            for i, t in enumerate(ev.targets)
        ]
        try:
            fit(ev.model, params, ev.train, k, ev.lr, None, True)
        finally:
            for h in hooks:
                h.remove()
    for t, factors in zip(ev.targets, seen, strict=True):
        if len(factors) != k:
            raise ValueError("incomplete gradient probe")
        residual = t.linear.weight.float() - ev.weights.get(t, min(cfg.Q)).float()
        for x, dy in factors:
            grad = dy.float().T @ x.float()
            iq[t.layer] += float((grad * residual).square().sum()) / k
        ir[t.layer] += float(spectral_energy(factors))
        factors.clear()
    return Importance(iq, ir, source="fisher_residual_and_gradient_spectrum")
