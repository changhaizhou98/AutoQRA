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
    """Fit adapters and measure held-out validation performance at each search budget."""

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
        calibration_samples=None,
        batch_size=1,
        shuffle=False,
        lora_alpha=None,
        metric=None,
        final_steps=None,
        final_epochs=None,
    ):
        from ..training.data import encode_example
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
        if lora_alpha is not None and (not math.isfinite(lora_alpha) or lora_alpha <= 0):
            raise ValueError("expected a positive LoRA alpha")
        if final_steps is not None and final_epochs is not None:
            raise ValueError("choose final_steps or final_epochs")
        for count in (batch_size, final_steps, final_epochs, calibration_samples):
            if count is not None and (type(count) is not int or count < 1):
                raise ValueError("training and calibration counts must be positive integers")
        if (final_steps or final_epochs) and inputs.test is None:
            raise ValueError("supply a test split for final training")
        self.final_steps = final_steps or (final_epochs or 0) * math.ceil(
            len(inputs.train) / batch_size
        )
        self.final_training = None
        self.batch_size = batch_size
        self.shuffle_seed = cfg.seed if shuffle else None
        self.lora_alpha = lora_alpha
        choices = "choices" in inputs.validation[0]
        self.metric = metric or ("choice_accuracy" if choices else "negative_nll")
        if self.metric not in ("choice_accuracy", "negative_nll") or (
            not choices and self.metric == "choice_accuracy"
        ):
            raise ValueError("incompatible validation metric")
        if scorer != "native" and (
            not choices or (inputs.test and "choices" not in inputs.test[0])
        ):
            raise ValueError("text evaluation requires native scoring")
        self.model = model.eval().requires_grad_(False)
        self.model.config.use_cache = False
        self.targets, self.cfg = inspect_blocks(self.model, cfg)
        self.mem = MemoryModel(self.cfg)
        self.weights = Weights(cfg.group_size, quantizer)
        self.inputs = inputs
        self.steps = tuple(steps)
        self.lr, self.scale, self.profile_steps = lr, scale, profile_steps
        self.limit = min(max_length, getattr(model.config, "max_position_embeddings", max_length))
        self.final_train = [encode_example(tokenizer, row, self.limit) for row in inputs.train]
        rows = inputs.calibration or inputs.train
        count = calibration_samples or (
            len(rows) if inputs.calibration else min(len(rows), profile_steps)
        )
        if count > len(rows):
            raise ValueError("more calibration samples requested than supplied")
        self.calibration = (
            [encode_example(tokenizer, row, self.limit) for row in rows[:count]]
            if inputs.calibration
            else self.final_train[:count]
        )
        self.train = self.final_train
        self.search_split = "train"
        self.score = ChoiceScorer(self.model, tokenizer, self.limit, scorer)
        self.states = {}
        self.records = []
        self.measurements = 0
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
            "metric": self.metric,
            "search_split": self.search_split,
            "calibration_samples": len(self.calibration),
            "batch_size": self.batch_size,
            "shuffle_seed": self.shuffle_seed,
            "lora_alpha": self.lora_alpha,
            "final_steps": self.final_steps,
            "profile_steps": self.profile_steps,
            "steps": list(self.steps),
            "lr": self.lr,
            "scale": self.scale if self.lora_alpha is None else None,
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
        if not self.mem.feasible(q, r):
            raise ValueError("allocation exceeds budget")
        with activate(
            self.targets,
            self.weights,
            q,
            r,
            self.cfg.seed,
            self.scale,
            self.states.get(key),
            alpha=self.lora_alpha,
        ) as params:
            yield params

    def measure(self, key, step, stage):
        from ..training.lora import fit
        from .likelihood import objective

        if self.closed or step not in self.steps:
            raise ValueError("invalid search state or step count")
        previous = self.states.get(key)
        is_high = step == self.steps[-1]
        with self.active(key) as params:
            state = fit(
                self.model,
                params,
                self.train,
                step,
                self.lr,
                previous,
                is_high,
                batch_size=self.batch_size,
                shuffle_seed=self.shuffle_seed,
            )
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
            "phigh" if is_high else "plow": objective(metrics, self.metric),
        }
        self.records.append(row)
        self.measurements += 1
        logging.getLogger(__name__).info(
            "Observation %d | %s | %d steps | %s %.6f on %d validation rows | %d bytes",
            self.measurements,
            stage,
            step,
            self.metric,
            objective(metrics, self.metric),
            metrics["total"],
            row["mem"],
        )
        return row

    def discard(self, key):
        self.states.pop(key, None)

    def test_selected(self, key):
        if self.closed or key not in self.states or self.states[key].steps != self.steps[-1]:
            raise ValueError("test requires the selected final-step checkpoint and is single-use")
        if self.inputs.test is None:
            raise ValueError("no held-out test split")
        self.closed = True
        if self.final_steps:
            from ..training.lora import fit

            # Keep only the selected allocation. Start fresh on instruction data.
            self.states.clear()
            with self.active(key) as params:
                state = fit(
                    self.model,
                    params,
                    self.final_train,
                    self.final_steps,
                    self.lr,
                    None,
                    True,
                    batch_size=self.batch_size,
                    shuffle_seed=self.shuffle_seed,
                )
                self.states[key] = state
                self.final_training = {
                    "q": list(key[0]),
                    "r": list(key[1]),
                    "split": "train",
                    "steps": state.steps,
                    "from_steps": 0,
                    "train_losses": state.losses,
                    "adapter_sha256": state.fingerprint(),
                }
                return {"adapter_sha256": state.fingerprint(), **self.score(self.inputs.test)}
        with self.active(key):
            return {
                "adapter_sha256": self.states[key].fingerprint(),
                **self.score(self.inputs.test),
            }
