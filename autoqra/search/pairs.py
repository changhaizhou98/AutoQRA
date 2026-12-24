"""Optional offline accumulation of matched LF/HF measurements for Eq. 10."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict
from pathlib import Path

from ..verify import verify_split
from .neighbors import freeze
from .phase2_evolution import summary


def protocol(ev):
    """Bind measurements to their training and validation protocol, independent of proposals."""
    import torch

    meta = ev.describe()
    for k in ("final_steps", "device", "cpu_threads", "profile_steps", "calibration_samples"):
        meta.pop(k)
    meta["data"] = {s: meta["data"][s] for s in ("train", "validation")}
    cfg = asdict(ev.cfg)
    for k in ("budget_bytes", "max_avg_bits", "base_model_id"):
        cfg.pop(k)
    if not meta["revision"]:
        # Local checkpoints may change in place. Read one tensor at a time.
        digest = hashlib.sha256()
        for name, t in ev.model.state_dict().items():
            digest.update(name.encode())
            digest.update(
                memoryview(t.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy())
            )
        meta["model"] = digest.hexdigest()
    tokenizer = ev.score.tokenizer
    if getattr(tokenizer, "backend_tokenizer", None) is not None:
        desc = tokenizer.backend_tokenizer.to_str()
    else:
        desc = json.dumps(tokenizer.get_vocab(), sort_keys=True)
    meta["tokenizer_sha256"] = hashlib.sha256(desc.encode()).hexdigest()
    return {"format": "autoqra.pairs.v1", "config": cfg, "evaluation": meta}


def _validate(rows, ev, space):
    from ..evaluation.likelihood import objective

    if [r["steps"] for r in rows] != list(ev.steps):
        raise ValueError("expected one measurement per rung")
    key = freeze(rows[0]["q"], rows[0]["r"])
    if not space.feasible(key):
        raise ValueError("infeasible paired allocation")
    size = space.mem.total_memory_bytes(*key)
    validation = ev.inputs.validation
    previous = []
    for row in rows:
        n = row["steps"]
        losses = row["train_losses"]
        if (
            freeze(row["q"], row["r"]) != key
            or row["mem"] != size
            or row["from_steps"] != len(previous)
            or losses[: len(previous)] != previous
            or len(losses) != n
            or not all(math.isfinite(x) and x >= 0 for x in losses)
            or len(row["adapter_sha256"]) != 64
        ):
            raise ValueError("inconsistent paired training history")
        previous = losses
        labels = verify_split(row["validation"], len(validation))
        for value, (key_id, label) in zip(validation, labels, strict=True):
            if value["id"] != key_id or ("choices" in value and value["answer"] != label):
                raise ValueError("paired validation labels changed")
        high = n == ev.steps[-1]
        if (
            row.get("phigh" if high else "plow") != objective(row["validation"], ev.metric)
            or ("plow" if high else "phigh") in row
        ):
            raise ValueError("paired score disagrees with measurement")
    return key


def read_pairs(paths, expected, ev, space):
    """Stream measurements, retaining only the small regression features and targets."""
    pairs = {step: [] for step in ev.steps[:-1]}
    seen = set()
    for path in paths:
        with Path(path).open(encoding="utf-8") as f:
            if json.loads(f.readline()) != expected:
                raise ValueError("incompatible paired-data protocol")
            count = 0
            for line in f:
                rows = json.loads(line)
                key = _validate(rows, ev, space)
                if key in seen:
                    raise ValueError("duplicate paired allocation")
                seen.add(key)
                for r in rows[:-1]:
                    pairs[r["steps"]].append((summary(r), rows[-1]["phigh"]))
                count += 1
            if not count:
                raise ValueError("no paired measurements")
    return pairs, seen


def collect_pairs(path, header, ev, space, count, seen):
    """Randomize *allocations* and train every one through all rungs. Never call test."""
    if count < 1:
        raise ValueError("collect_pairs must be positive")
    enc = space.enc
    rng = space.rng
    n = ev.cfg.num_layers
    initial = len(seen)
    with Path(path).open("x", encoding="utf-8") as f:
        f.write(json.dumps(header, allow_nan=False) + "\n")
        for _ in range(max(1000, count * 100)):
            key = space.repair(rng.choices(enc.Q, k=n), rng.choices(enc.R, k=n))
            if key in seen:
                continue
            rows = [ev.measure(key, t, "collect") for t in ev.steps]
            _validate(rows, ev, space)
            f.write(json.dumps(rows, allow_nan=False) + "\n")
            f.flush()
            seen.add(key)
            ev.discard(key)
            ev.records.clear()
            if len(seen) - initial == count:
                return {"collected": count, "steps": list(ev.steps)}
    raise ValueError(f"sampled {len(seen) - initial} distinct feasible allocations out of {count}")


def write_promoted(path, header, ev, space, known):
    """Export only newly matched trajectories. BO and holdout scores stay out."""
    history = {}
    for row in ev.records:
        if row["stage"] not in ("screen", "evolution"):
            continue
        key = freeze(row["q"], row["r"])
        if key not in known:
            history.setdefault(key, []).append(row)
    complete = [rows for rows in history.values() if rows[-1]["steps"] == ev.steps[-1]]
    if not complete:
        return 0
    with Path(path).open("x", encoding="utf-8") as f:
        f.write(json.dumps(header, allow_nan=False) + "\n")
        for rows in complete:
            _validate(rows, ev, space)
            f.write(json.dumps(rows, allow_nan=False) + "\n")
    return len(complete)
