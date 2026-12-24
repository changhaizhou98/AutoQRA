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


def test_greedy_fill_and_compensation_use_real_byte_deltas():
    import random

    from autoqra import ConfigEncoding, MemoryModel
    from autoqra.search.neighbors import adjacent
    from autoqra.search.operators import Space

    cfg = AutoQRAConfig(
        3,
        [2, 4, 8],
        [2, 4, 8],
        layer_param_bytes=[1024] * 3,
        lora_params_per_rank=[64] * 3,
        budget_bytes=3000,
        max_avg_bits=4,
    )
    mem = MemoryModel(cfg)
    imp = Importance([3, 2, 1], [1, 2, 3])
    space = Space(ConfigEncoding(cfg.Q, cfg.R), imp, mem, random.Random(4))
    key = space.warm_start()
    assert space.feasible(key) and key != space.base
    assert list(key[0]) == sorted(key[0], reverse=True)
    assert list(key[1]) == sorted(key[1])
    size = mem.total_memory_bytes(*key)
    for other in adjacent(key, space.enc):
        if mem.total_memory_bytes(*other) > size:
            assert not space.feasible(other)
    over = ((4, 4, 4), (4, 4, 4))
    corrected = space.repair(*over, protect=(0, 2))
    assert corrected[0][2] == 4 and space.feasible(corrected)
    assert space.repair(*corrected) == corrected


def test_constraint_violation_precedes_performance():
    from autoqra.core.pareto import non_dominated_sort_constrained

    assert non_dominated_sort_constrained(
        [(10, 10), (2, 2), (0, 0)], [True, False, False], [0, 2, 3]
    ) == [[0], [1], [2]]


def test_trust_region_requires_global_improvement(monkeypatch):
    from autoqra import PhaseIEvolution, PhaseIIBO

    cfg = AutoQRAConfig(1, [2, 4, 8], [2])
    search = PhaseIEvolution(cfg, Importance.neutral(1))

    def key(q):
        return ((q,), (2,))

    def report(q, score):
        return {
            "q": [q],
            "r": [2],
            "mem": search.mem.total_memory_bytes(*key(q)),
            "proxy_score": score,
        }

    search.archive = {key(2): report(2, 0.9), key(8): report(8, 0.1)}
    bo = PhaseIIBO(search, alpha=1.0)
    regions = bo._regions(2, 2, 2)
    monkeypatch.setattr(bo, "_regions", lambda *_: regions)
    monkeypatch.setattr(bo, "_pool", lambda *_: {key(4): 1})

    def measured(candidate, stage):
        search.archive[candidate] = report(4, 0.5)
        return search.archive[candidate]

    monkeypatch.setattr(search, "assess", measured)
    best, history = bo.run(iterations=1, epsilon_ei=0, radius=2)
    assert best["q"] == [2] and not history[0]["improved"]
    assert [(r.center, r.radius, r.trials) for r in regions] == [(key(2), 2, 0), (key(8), 1, 1)]
    regions[1].update(key(4), True, 2.0, 0.5, 1, 4)
    assert regions[1].center == key(4) and regions[1].radius == 2
