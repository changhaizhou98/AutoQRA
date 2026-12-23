"""One frozen backbone per run. No scores are read from disk or estimated here."""

from __future__ import annotations

import logging
import math
from contextlib import contextmanager

from ..core.config import PRESETS
from ..core.memory import MemoryModel


def load_backbone(preset, model_path=None, revision=None, device="auto", offline=False):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, __version__

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    name = model_path or PRESETS[preset].model
    revision = revision or (None if model_path else PRESETS[preset].revision)
    dtype = torch.float32
    if torch.device(device).type == "cuda" and torch.cuda.is_bf16_supported():
        dtype = torch.bfloat16
    kw = {"revision": revision, "local_files_only": offline, "trust_remote_code": False}
    tokenizer = AutoTokenizer.from_pretrained(name, **kw)
    kw["dtype" if int(__version__.split(".")[0]) >= 5 else "torch_dtype"] = dtype
    model = AutoModelForCausalLM.from_pretrained(name, **kw).to(device)
    return model, tokenizer


class RealTaskEvaluator:
    """Train at an increasing step budget and measure simple choice accuracy."""

    def __init__(
        self,
        cfg,
        model,
        tokenizer,
        inputs,
        *,
        quantizer="rtn",
        scorer="native",
        steps=(1, 2),
        lr=2e-4,
        scale=2.0,
        max_length=512,
        profile_steps=1,
    ):
        from ..training.data import encode_pair
        from ..training.quantize import Weights, inspect_blocks
        from .likelihood import ChoiceScorer

        if (
            len(steps) < 2
            or list(steps) != sorted(set(steps))
            or any(type(t) is not int or t < 1 for t in steps)
        ):
            raise ValueError("supply increasing positive training steps, e.g. 1 2")
        if min(lr, scale) <= 0 or not math.isfinite(lr * scale) or profile_steps < 1:
            raise ValueError("invalid learning rate, adapter scale or probe step count")
        if quantizer not in ("hqq", "rtn") or not set(cfg.Q) <= {2, 3, 4, 5, 6, 8, 16}:
            raise ValueError("unsupported quantization setting")
        self.model = model.eval().requires_grad_(False)
        self.model.config.use_cache = False
        self.targets, self.cfg = inspect_blocks(self.model, cfg)
        self.mem = MemoryModel(self.cfg)
        self.weights = Weights(cfg.group_size, quantizer)
        self.inputs = inputs
        self.steps = tuple(steps)
        self.lr, self.scale, self.profile_steps = lr, scale, profile_steps
        self.limit = min(max_length, getattr(model.config, "max_position_embeddings", max_length))
        self.train = [
            encode_pair(tokenizer, row["prompt"], row["answer"], self.limit) for row in inputs.train
        ]
        self.score = ChoiceScorer(self.model, tokenizer, self.limit, scorer)
        self.states = {}
        self.records = []
        self.closed = False

    def describe(self):
        from importlib.metadata import version

        import torch

        deps = ["torch", "transformers"]
        if self.weights.backend == "hqq":
            deps.append("hqq")
        if self.score.backend == "lm_eval":
            deps.append("lm-eval")
        return {
            "model": str(self.model.config.name_or_path),
            "versions": {k: version(k) for k in deps},
            "revision": getattr(self.model.config, "_commit_hash", None),
            "device": str(self.model.device),
            "dtype": str(self.model.dtype),
            "cpu_threads": torch.get_num_threads(),
            "matmul_precision": torch.get_float32_matmul_precision(),
            "quantizer": self.weights.backend,
            "scorer": self.score.backend,
            "metric": "choice_accuracy",
            "profile_steps": self.profile_steps,
            "steps": list(self.steps),
            "lr": self.lr,
            "scale": self.scale,
            "max_length": self.limit,
            "data": self.inputs.describe(),
        }

    def profile(self):
        from ..training.profile import calibrate

        return calibrate(self)

    @contextmanager
    def active(self, key):
        from ..training.lora import activate

        q, r = key
        size = self.mem.total_memory_bytes(q, r)
        if self.cfg.budget_bytes is not None and size > self.cfg.budget_bytes:
            raise ValueError("allocation exceeds budget")
        with activate(
            self.targets, self.weights, q, r, self.cfg.seed, self.scale, self.states.get(key)
        ) as params:
            yield params

    def measure(self, key, step, stage):
        from ..training.lora import fit

        if self.closed or step not in self.steps:
            raise ValueError("invalid search state or step count")
        previous = self.states.get(key)
        is_high = step == self.steps[-1]
        with self.active(key) as params:
            state = fit(self.model, params, self.train, step, self.lr, previous, is_high)
            metrics = self.score(self.inputs.validation)
        self.states[key] = state
        q, r = key
        row = {
            "q": list(q),
            "r": list(r),
            "mem": self.mem.total_memory_bytes(q, r),
            "stage": stage,
            "steps": step,
            "from_steps": previous.steps if previous else 0,
            "adapter_sha256": state.fingerprint(),
            "train_losses": state.losses,
            "validation": metrics,
            "phigh" if is_high else "plow": metrics["accuracy"],
        }
        self.records.append(row)
        logging.getLogger(__name__).info(
            "Observation %d | %s | %d steps | validation %d/%d | %d bytes",
            len(self.records),
            stage,
            step,
            metrics["correct"],
            metrics["total"],
            row["mem"],
        )
        return row

    def discard(self, key):
        self.states.pop(key, None)

    def test_selected(self, key):
        if self.closed or key not in self.states or self.states[key].steps != self.steps[-1]:
            raise ValueError("test requires the selected final-step checkpoint and is single-use")
        self.closed = True
        with self.active(key):
            return {
                "adapter_sha256": self.states[key].fingerprint(),
                **self.score(self.inputs.test),
            }
