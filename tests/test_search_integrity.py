"""Regression tests for the score source, memory budget and sensitivity schema."""

import json

import numpy as np
import pytest

from autoqra import AutoQRA, AutoQRAConfig, Importance
from autoqra.core.config import PROJECTIONS
from autoqra.core.pareto import hypervolume_2d
from autoqra.search.phase3_bo import expected_improvement


def test_profile_schema_never_silently_fills_holes(tmp_path):
    path = tmp_path / "profile.json"
    for obj in (
        {},
        {"loss": {"0.self_attn.q_proj": 1.0}},
        {"backbone_metric_per_layer": {"0": 1}, "lora_metric_per_layer": {"0": 1, "1": 0}},
        {
            "backbone_metric_per_layer": {"0": 2, "1": float("nan")},
            "lora_metric_per_layer": {"0": 2, "1": 1},
        },
    ):
        path.write_text(json.dumps(obj))
        with pytest.raises(ValueError):
            Importance.from_json(path, 2)
    path.write_text('{"loss": {}, "loss": {}}')
    with pytest.raises(ValueError, match="duplicate"):
        Importance.from_json(path, 2)


def test_complete_legacy_profile_reports_missing_rank_measurements(tmp_path):
    path = tmp_path / "profile.json"
    path.write_text(
        json.dumps(
            {"loss": {f"{i}.{name}": float(i + 1) for i in range(3) for name in PROJECTIONS}}
        )
    )
    imp = Importance.from_json(path, 3)
    np.testing.assert_allclose(imp.I_q, [0, 0.5, 1])
    np.testing.assert_allclose(imp.I_r, [0.5] * 3)
    assert not imp.rank_measured
    assert imp.describe()["raw_r"] is None


def test_proxy_is_reproducible_and_does_not_emit_accuracy(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("unexpected score perturbation")

    monkeypatch.setattr(np.random, "normal", forbidden)
    cfg = AutoQRAConfig(5, [2, 3, 4, 8], [2, 4, 8], seed=10, budget_bytes=5e7)

    def search(n):
        run = AutoQRA(cfg)
        return run.run(
            tmp_path / n, {"pop_size": 6, "generations": 2, "promote_k": 2}, 0.6, iterations=2
        )

    result = search("one")
    assert result == search("two")
    assert json.loads((tmp_path / "one" / "result.json").read_text()) == result
    assert result["phase3_history"]
    text = json.dumps(result)
    for name in ("phigh", "plow", "accuracy", "validation", "train_losses"):
        assert name not in text
    assert all(r["mem"] <= cfg.budget_bytes and "proxy_score" in r for r in result["observations"])
    with pytest.raises(FileExistsError):
        search("one")


def test_invalid_settings_and_exhausted_space(tmp_path):
    cfg = AutoQRAConfig(2, [4], [4])
    run = AutoQRA(cfg)
    result = run.run(tmp_path / "one", {"pop_size": 5, "generations": 2}, 0.7)
    assert len(result["observations"]) == 1
    assert result["phase3_history"] == []
    with pytest.raises(ValueError, match="budget"):
        AutoQRA(AutoQRAConfig(2, [2, 4], [2], budget_bytes=1)).run(tmp_path / "bad")
    assert not (tmp_path / "bad" / "result.json").exists()
    with pytest.raises(ValueError, match="alpha"):
        run.run(tmp_path / "a", phase3_alpha=1.1)
    with pytest.raises(ValueError):
        run.run(tmp_path / "bad-mode", {"lf_eval_mode": "missing"})


def test_hypervolume_unions_overlaps_once():
    assert hypervolume_2d(
        [(0.1, 0.7), (0.4, 0.2), (0.4, 0.2), (0.8, 0.9), (1.1, -1)], (1, 1)
    ) == pytest.approx(0.57)


def test_gp_acquisition_favors_a_new_point_when_observations_are_tied():
    scores = expected_improvement(np.array([[0.0]]), np.array([0.0]), np.array([[0.0], [2.0]]))
    assert scores[1] > scores[0] >= 0


def test_bad_real_parameters_do_not_fall_back_to_proxy(tmp_path):
    cfg = AutoQRAConfig(2, [4], [4])
    run = AutoQRA(cfg, real_eval_params={"preset": "invalid"})
    with pytest.raises(ValueError, match="preset"):
        run.run(tmp_path / "failed", {"lf_eval_mode": "real_task"})
    assert not list((tmp_path / "failed").iterdir())
