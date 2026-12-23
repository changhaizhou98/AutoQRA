"""Command line interface for proxy checks, measured search and allocation replay."""

import argparse
import json
import logging
from pathlib import Path

from .autoqra_runner import AutoQRA
from .core.config import PRESETS, AutoQRAConfig


def build_parser():
    parser = argparse.ArgumentParser(prog="autoqra", description=__doc__)
    add = parser.add_argument
    add("--lf_eval_mode", choices=["proxy", "real_task"], default="proxy")
    add("--preset", choices=sorted(PRESETS), default="qwen2.5-0.5b")
    add("--model_path", help="Local Transformers causal LM or Hub model ID, overrides the preset")
    add("--revision")
    add("--num_layers", type=int, help="Optional check against the actual depth")
    add("--bits", nargs="+", type=int, default=[2, 3, 4, 8])
    add("--ranks", nargs="+", type=int, default=[4, 8, 16])
    add("--group_size", type=int, default=128)
    add("--budget_bytes", type=float, help="Logical storage for searched matrices only")
    add("--target_avg_bits", type=float, help="Optional soft target for proxy mode only")
    add("--max_lowbit_fraction", type=float, default=1.0)
    add("--importance_json", type=Path, help="Optional precomputed sensitivity profile")
    add("--seed", type=int, default=42)
    add("--phase2_pop", type=int, default=3)
    add("--phase2_generations", type=int, default=1)
    add("--phase2_promote", type=int, default=1)
    add("--phase2_gamma", type=float, default=1.5)
    add("--eta", type=float, default=2)
    add("--hv_patience", type=int, default=3)
    add("--phase3_alpha", type=float, default=0.6)
    add("--phase3_iterations", type=int, default=1)
    add("--regions", type=int, default=3)
    add("--epsilon_ei", type=float, default=1e-6)
    add("--outdir", type=Path, required=True, help="New or empty directory")
    add(
        "--allocation",
        type=Path,
        help="Evaluate one q/r pair or the winner of a previous result.json",
    )
    real = parser.add_argument_group("real_task").add_argument
    real("--steps", nargs="+", type=int, default=[1, 2], help="Cumulative optimizer steps")
    real("--profile_steps", type=int, default=1)
    real("--lr", type=float, default=2e-4)
    real("--scale", type=float, default=2.0, help="LoRA multiplier alpha / rank")
    real("--dataset", choices=["mmlu", "gsm8k"], default="mmlu", help="Public training slice")
    for split in ("train", "validation", "test"):
        real(f"--{split}_size", type=int)
        real(f"--{split}_file", type=Path)
    real("--quantizer", choices=["rtn", "hqq"], default="rtn")
    real("--scorer", choices=["native", "lm_eval"], default="native")
    real("--device", default="auto")
    real(
        "--cpu_threads", type=int, help="PyTorch intra-op thread count for repeatable CPU settings"
    )
    real("--max_length", type=int, default=512)
    real("--offline", action="store_true")
    return parser


def main(argv=None):
    parser = build_parser()
    a = parser.parse_args(argv)
    if a.cpu_threads is None:
        return _run(a, parser)
    if a.cpu_threads < 1 or a.lf_eval_mode != "real_task":
        parser.error("--cpu_threads needs real_task and a positive thread count")
    import torch

    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(a.cpu_threads)
        return _run(a, parser)
    finally:
        torch.set_num_threads(previous)


def _run(a, parser):
    logging.basicConfig(format="%(message)s")
    logging.getLogger("autoqra").setLevel(logging.INFO)
    preset = PRESETS[a.preset]
    n = preset.layers
    w, b = preset.counts()
    if a.model_path:
        if a.lf_eval_mode != "real_task":
            parser.error("--model_path needs --lf_eval_mode real_task")
        from transformers import AutoConfig

        n = AutoConfig.from_pretrained(
            a.model_path, revision=a.revision, local_files_only=a.offline, trust_remote_code=False
        ).num_hidden_layers
    if a.num_layers is not None and a.num_layers != n:
        parser.error(f"model has {n} blocks")
    if a.lf_eval_mode == "proxy" and any(
        x is not None
        for x in (
            a.train_file,
            a.validation_file,
            a.test_file,
            a.train_size,
            a.validation_size,
            a.test_size,
            a.allocation,
        )
    ):
        parser.error("data or allocation supplied in proxy mode")
    cfg = AutoQRAConfig(
        n,
        a.bits,
        a.ranks,
        layer_param_bytes=[w] * n,
        lora_params_per_rank=[b] * n,
        budget_bytes=a.budget_bytes,
        group_size=a.group_size,
        seed=a.seed,
    )
    real = {
        key: vars(a)[key]
        for key in (
            "preset",
            "model_path",
            "revision",
            "steps",
            "profile_steps",
            "lr",
            "scale",
            "dataset",
            "train_file",
            "validation_file",
            "test_file",
            "train_size",
            "validation_size",
            "test_size",
            "quantizer",
            "scorer",
            "device",
            "max_length",
            "offline",
        )
    }
    runner = AutoQRA(
        cfg,
        a.importance_json,
        real,
        max_lowbit_fraction=a.max_lowbit_fraction,
        target_avg_bits=a.target_avg_bits,
    )
    allocation = None
    if a.allocation:
        data = json.loads(a.allocation.read_text())
        allocation = data.get("phase3_best", data)
    result = runner.run(
        a.outdir,
        {
            "pop_size": a.phase2_pop,
            "generations": a.phase2_generations,
            "promote_k": a.phase2_promote,
            "gamma": a.phase2_gamma,
            "eta": a.eta,
            "hv_patience": a.hv_patience,
            "lf_eval_mode": a.lf_eval_mode,
        },
        a.phase3_alpha,
        iterations=a.phase3_iterations,
        regions=a.regions,
        epsilon_ei=a.epsilon_ei,
        allocation=allocation,
    )
    print(
        f"{a.lf_eval_mode} | {len(result['observations'])} observations | {a.outdir / 'result.json'}"
    )
    if a.lf_eval_mode == "real_task":
        test = result["test"]
        print(
            f"Held-out choice accuracy {test['correct']}/{test['total']} ({test['accuracy']:.4f})"
        )
    else:
        print("Proxy only. No training or task evaluation was performed.")


if __name__ == "__main__":
    main()
