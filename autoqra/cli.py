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
    add(
        "--recipe",
        choices=["method", "smoke"],
        default="smoke",
        help="Paper algorithm on local inputs or a small installation check",
    )
    add("--lf_eval_mode", choices=["proxy", "real_task"])
    add("--preset", choices=sorted(PRESETS), default="qwen2.5-0.5b")
    add("--model_path", help="Local Transformers causal LM or Hub model ID, overrides the preset")
    add("--revision")
    add("--num_layers", type=int, help="Optional check against the actual depth")
    add("--bits", nargs="+", type=int)
    add("--ranks", nargs="+", type=int)
    add("--group_size", type=int, default=128)
    add("--budget_bytes", type=float, help="Logical storage for searched matrices only")
    add("--max_avg_bits", type=float, help="Optional upper bound on mean block precision")
    add("--target_avg_bits", type=float, help="Optional soft target for proxy mode only")
    add("--max_lowbit_fraction", type=float, default=1.0)
    add("--importance_json", type=Path, help="Optional precomputed sensitivity profile")
    add("--seed", type=int, default=42)
    add("--search_seed", type=int, help="Proposal RNG only, defaults to --seed")
    add("--phase2_pop", type=int)
    add("--phase2_generations", type=int)
    add("--phase2_promote", type=int)
    add("--phase2_gamma", type=float, default=1.5)
    add("--eta", type=float)
    add("--hv_patience", type=int, default=3)
    add("--hv_tolerance", type=float, default=1e-4)
    add("--phase3_alpha", type=float)
    add("--phase3_iterations", type=int)
    add("--regions", type=int)
    add("--epsilon_ei", type=float)
    add("--low_trials", type=int, help="Candidates evaluated at the lowest fidelity per generation")
    add("--min_pairs", type=int, help="Per-rung minimum distinct training pairs, defaults to 2L+3")
    add("--collect_pairs", type=int, help="Measure N fresh configurations at every rung, then exit")
    add("--pairs_from", type=Path, nargs="+", default=[], help="Matched pair_bank.jsonl files")
    add(
        "--save_pairs",
        action="store_true",
        help="Export newly completed search trajectories for reuse",
    )
    add("--region_samples", type=int, default=10)
    add("--region_limit", type=int, default=5)
    add("--diversity", type=int, default=2)
    add("--radius", type=int, default=1)
    add("--min_radius", type=int, default=1)
    add("--max_radius", type=int, default=4)
    add("--grow", type=float, default=2.0)
    add("--shrink", type=float, default=0.5)
    add("--outdir", type=Path, required=True, help="New or empty directory")
    add(
        "--allocation",
        type=Path,
        help="Evaluate one q/r pair or the winner of a previous result.json",
    )
    real = parser.add_argument_group("real_task").add_argument
    real("--steps", nargs="+", type=int, help="Cumulative optimizer steps")
    real("--profile_steps", type=int)
    real("--calibration_file", type=Path)
    real("--calibration_samples", type=int)
    real("--batch_size", type=int, default=1, help="Examples accumulated per optimizer update")
    real("--metric", choices=["negative_nll", "choice_accuracy"])
    final = parser.add_mutually_exclusive_group()
    final.add_argument("--final_steps", type=int, help="Fresh training of the selected allocation")
    final.add_argument("--final_epochs", type=int)
    real("--lr", type=float, default=2e-4)
    scale = parser.add_mutually_exclusive_group()
    scale.add_argument("--scale", type=float, help="Constant multiplier for every rank")
    scale.add_argument("--lora_alpha", type=float, help="Use alpha divided by each local rank")
    real("--dataset", choices=["mmlu", "gsm8k"], default="mmlu", help="Public training slice")
    for split in ("train", "validation", "test"):
        real(f"--{split}_size", type=int)
        real(f"--{split}_file", type=Path)
    real("--quantizer", choices=["rtn", "hqq"])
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
    method = a.recipe == "method"
    if a.lf_eval_mode is None:
        a.lf_eval_mode = "real_task" if method else "proxy"
    if method and a.lf_eval_mode != "real_task":
        parser.error("method needs real evaluations")
    if not method and a.phase3_alpha is None:
        a.phase3_alpha = 0.6
    if a.bits is None:
        a.bits = [2, 4, 8] if method else [2, 3, 4, 8]
    if a.ranks is None:
        a.ranks = [4, 8, 16]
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
            a.calibration_file,
            a.final_steps,
            a.final_epochs,
            a.collect_pairs,
            a.pairs_from or None,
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
        max_avg_bits=a.max_avg_bits,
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
            "calibration_file",
            "calibration_samples",
            "batch_size",
            "final_steps",
            "final_epochs",
            "lora_alpha",
            "metric",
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
        if vars(a)[key] is not None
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
    evolution = {
        "pop_size": a.phase2_pop,
        "generations": a.phase2_generations,
        "promote_k": a.phase2_promote,
        "gamma": a.phase2_gamma,
        "eta": a.eta,
        "hv_patience": a.hv_patience,
        "hv_tolerance": a.hv_tolerance,
        "lf_eval_mode": a.lf_eval_mode,
        "low_trials": a.low_trials,
    }
    result = runner.run(
        a.outdir,
        {k: v for k, v in evolution.items() if v is not None},
        a.phase3_alpha,
        recipe=a.recipe,
        search_seed=a.search_seed,
        iterations=a.phase3_iterations,
        regions=a.regions,
        epsilon_ei=a.epsilon_ei,
        allocation=allocation,
        pairs_from=a.pairs_from,
        pair_count=a.collect_pairs,
        min_pairs=a.min_pairs,
        save_pairs=a.save_pairs,
        region_options={
            name: vars(a)[name]
            for name in (
                "region_samples",
                "region_limit",
                "diversity",
                "radius",
                "min_radius",
                "max_radius",
                "grow",
                "shrink",
            )
        },
    )
    if "collected" in result:
        print(f"Measured {result['collected']} allocations | {a.outdir / 'pair_bank.jsonl'}")
        return
    print(
        f"{a.recipe} | {a.lf_eval_mode} | {len(result['observations'])} observations | {a.outdir / 'result.json'}"
    )
    if a.lf_eval_mode == "real_task":
        if "test" not in result:
            print("Selection complete. No test split was supplied.")
            return
        test = result["test"]
        if "token_nll" in test:
            print(f"Held-out NLL {test['token_nll']:.6f} over {test['tokens']} tokens")
            return
        print(
            f"Held-out choice accuracy {test['correct']}/{test['total']} ({test['accuracy']:.4f})"
        )
    else:
        print("Proxy only. No training or task evaluation was performed.")


if __name__ == "__main__":
    main()
