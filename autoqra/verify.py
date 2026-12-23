"""Recompute decisions from recorded log likelihoods. This checks internal consistency."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from .core.config import AutoQRAConfig
from .core.memory import MemoryModel
from .search.neighbors import freeze


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_split(split, expected_total):
    ids = []
    hits = 0
    nll = 0.0
    for item in split["items"]:
        ids.append(item["id"])
        values = item["loglikelihoods"]
        _require(
            len(values) > 1 and all(math.isfinite(s) and s <= 1e-5 for s in values),
            "invalid log likelihoods",
        )
        target = item["answer"]
        _require(type(target) is int and 0 <= target < len(values), "invalid answer index")
        winner = max(range(len(values)), key=values.__getitem__)
        _require(winner == item["prediction"], "recorded prediction disagrees with likelihoods")
        hits += winner == target
        nll -= values[target]
    _require(
        len(ids) == len(set(ids)) == expected_total == split["total"] > 0,
        "missing or duplicate items",
    )
    _require(
        hits == split["correct"] and hits / len(ids) == split["accuracy"], "incorrect accuracy"
    )
    _require(math.isclose(nll / len(ids), split["mean_answer_nll"], abs_tol=1e-10), "incorrect NLL")
    return [(r["id"], r["answer"]) for r in split["items"]]


def verify_result(result):
    """Check denominators, promotions, provenance of selected scores and holdout isolation."""
    _require(result["method"] == "AutoQRA", "this output belongs to another method")
    _require(result["mode"] == "real_task", "only real_task produces measurements")
    meta = result["evaluation"]
    steps = meta["steps"]
    mem = MemoryModel(AutoQRAConfig(**result["config"]))
    validation = None
    measured = {}
    earlier = {}
    for row in result["observations"]:
        key = freeze(row["q"], row["r"])
        size = mem.total_memory_bytes(*key)
        _require(
            row["mem"] == size and (mem.cfg.budget_bytes is None or size <= mem.cfg.budget_bytes),
            "inconsistent memory or infeasible allocation",
        )
        step = row["steps"]
        _require(
            step in steps
            and len(row["train_losses"]) == step
            and all(math.isfinite(x) and x >= 0 for x in row["train_losses"]),
            "invalid training history",
        )
        if row["from_steps"]:
            old = earlier.get((key, row["from_steps"]))
            _require(
                old is not None
                and row["from_steps"] < step
                and old == row["train_losses"][: row["from_steps"]],
                "missing promotion history",
            )
        _require((key, step) not in earlier, "duplicate observation")
        earlier[key, step] = row["train_losses"]
        labels = verify_split(row["validation"], meta["data"]["validation"]["count"])
        if validation is None:
            validation = labels
        _require(validation == labels, "validation examples changed during selection")
        high = step == steps[-1]
        _require(
            row["phigh" if high else "plow"] == row["validation"]["accuracy"]
            and ("plow" if high else "phigh") not in row,
            "incorrect score source",
        )
        if high:
            measured[key] = row
    winner = result["phase3_best"]
    for point in [
        *result["phase2"]["pareto"],
        *result["phase3_history"],
        *result["frontier"],
        winner,
    ]:
        key = freeze(point["q"], point["r"])
        _require(
            key in measured
            and all(
                point[k] == measured[key][k]
                for k in ("adapter_sha256", "steps", "phigh", "mem", "stage")
            ),
            "reported point lacks a matching final-step measurement",
        )
    test = result["test"]
    _require(
        winner["adapter_sha256"] == test["adapter_sha256"], "wrong checkpoint on held-out split"
    )
    held_out = verify_split(test, meta["data"]["test"]["count"])
    _require(
        not {k for k, _ in validation}.intersection(k for k, _ in held_out),
        "validation and test IDs overlap",
    )
    return len(measured)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    result = json.loads(parser.parse_args().result.read_text())
    count = verify_result(result)
    print(f"Verified {count} final-step allocations and one held-out evaluation.")


if __name__ == "__main__":
    main()
