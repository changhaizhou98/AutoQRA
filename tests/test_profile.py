import numpy as np
import pytest

from autoqra import ConfigEncoding
from autoqra.search.screening import promote


def test_early_promotions_and_paired_screening():
    enc = ConfigEncoding([2, 4, 8], [2, 4])
    rows = [
        {"q": [q], "r": [r], "plow": s, "mem": q * 8 + r}
        for q, r, s in [(2, 2, 0.2), (2, 4, 0.3), (4, 2, 0.25), (4, 4, 0.4)]
    ]
    assert promote(rows, [], enc, 2) == ([3, 1], "measured_low")
    before = [dict(row) for row in rows]
    survivors, source = promote(rows, list(zip(rows, [0.5, 0.4, 0.2, 0.1], strict=True)), enc, 2)
    assert source == "paired_huber" and len(set(survivors)) == 2
    assert before == rows and all("phigh" not in r for r in rows)


@pytest.mark.parametrize("tokens", [3, 15])
def test_spectral_energy_uses_singular_values_of_the_mean_gradient(tokens):
    torch = pytest.importorskip("torch")
    from autoqra.training.profile import spectral_energy

    gen = torch.Generator().manual_seed(18)
    factors = [
        (torch.randn(tokens, 11, generator=gen), torch.randn(tokens, 9, generator=gen))
        for _ in range(2)
    ]
    g = sum(y.T @ x for x, y in factors) / len(factors)
    expected = torch.linalg.svdvals(g)[:8].square().sum()
    np.testing.assert_allclose(spectral_energy(factors).item(), expected.item(), rtol=1e-5)


def test_fisher_matches_independent_per_example_autograd(assets):
    torch = pytest.importorskip("torch")
    from autoqra import RealTaskEvaluator
    from autoqra.evaluation.likelihood import training_loss
    from autoqra.training.profile import fisher_residual

    ev = RealTaskEvaluator(*assets, calibration_samples=2, profile_steps=1)
    actual = fisher_residual(ev)
    expected = np.zeros(ev.cfg.num_layers)
    weights = [t.linear.weight.requires_grad_(True) for t in ev.targets]
    for example in ev.calibration:
        gradients = torch.autograd.grad(training_loss(ev.model, example), weights)
        for target, grad in zip(ev.targets, gradients, strict=True):
            residual = target.linear.weight.detach() - ev.weights.get(target, min(ev.cfg.Q))
            expected[target.layer] += float((grad * residual).square().sum()) / len(ev.calibration)
    np.testing.assert_allclose(actual, expected, rtol=1e-5)
