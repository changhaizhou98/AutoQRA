"""Run one isolated search. A failed evaluation never yields a selected result."""

from __future__ import annotations

import json
import os
from dataclasses import asdict
from pathlib import Path

from .core.config import PRESETS
from .core.importance import Importance
from .evaluation.real_task import RealTaskEvaluator, load_backbone
from .search.neighbors import freeze
from .search.phase2_evolution import PhaseIEvolution
from .search.phase3_bo import PhaseIIBO
from .training.data import local_inputs, public_inputs


def _new_run(outdir):
    root = Path(outdir)
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        raise FileExistsError(f"choose an empty output directory instead of {root}")
    # Exclusive claim prevents two searches from writing the same directory.
    with (root / "running").open("x") as handle:
        handle.write(str(os.getpid()))
    return root


def _save(root, name, obj):
    content = json.dumps(obj, indent=2, allow_nan=False) + "\n"
    tmp = root / (name + ".tmp")
    tmp.write_text(content, encoding="utf-8")
    tmp.replace(root / name)


def make_evaluator(cfg, options):
    options = dict(options or {})
    preset = options.pop("preset", "qwen2.5-0.5b")
    if preset not in PRESETS:
        raise ValueError(f"unknown model preset {preset}")
    offline = options.pop("offline", False)
    paths = [options.pop(k, None) for k in ("train_file", "validation_file", "test_file")]
    calibration = options.pop("calibration_file", None)
    dataset = options.pop("dataset", "mmlu")
    sizes = [options.pop(k, None) for k in ("train_size", "validation_size", "test_size")]
    if any(paths) or calibration:
        if not all(paths[:2]) or any(v is not None for v in sizes) or dataset != "mmlu":
            raise ValueError(
                "provide training and validation JSONL files without public dataset options"
            )
        data = local_inputs(*paths, calibration=calibration)
    else:
        data = public_inputs(dataset, *(4 if n is None else n for n in sizes), offline=offline)
    model, tokenizer = load_backbone(
        preset,
        options.pop("model_path", None) or cfg.base_model_id,
        options.pop("revision", None),
        options.pop("device", "auto"),
        offline,
    )
    return RealTaskEvaluator(cfg, model, tokenizer, data, **options)


class AutoQRA:
    """The historical phase2/phase3 option names refer to evolution and refinement."""

    def __init__(
        self,
        cfg,
        importance_json=None,
        real_eval_params=None,
        *,
        max_lowbit_fraction=1.0,
        target_avg_bits=None,
    ):
        self.cfg = cfg
        self.importance_json = importance_json
        self.real_eval_params = real_eval_params
        self.max_lowbit_fraction = max_lowbit_fraction
        self.target_avg_bits = target_avg_bits

    def run(
        self,
        outdir,
        phase2_kwargs=None,
        phase3_alpha=None,
        *,
        recipe="custom",
        iterations=None,
        regions=None,
        epsilon_ei=None,
        search_seed=None,
        region_options=None,
        pairs_from=(),
        save_pairs=False,
        pair_count=None,
        min_pairs=None,
        evaluator=None,
        allocation=None,
    ):
        if recipe not in ("custom", "method", "smoke"):
            raise ValueError("unknown search recipe")
        method = recipe == "method"
        args = dict(phase2_kwargs or {})
        mode = args.pop(
            "lf_eval_mode",
            "real_task" if method or evaluator is not None or self.real_eval_params else "proxy",
        )
        options = dict(self.real_eval_params or {})
        if method:
            if mode != "real_task":
                raise ValueError("method search requires measured evaluations")
            if evaluator is None and (
                not options.get("train_file")
                or not options.get("validation_file")
                or not options.get("steps")
            ):
                raise ValueError("supply local training and validation data and explicit --steps")
            if self.cfg.budget_bytes is None:
                raise ValueError("set --budget_bytes for the method's hard memory constraint")
            options.setdefault("quantizer", "hqq")
            options.setdefault("shuffle", True)
            args = {
                "pop_size": 12,
                "low_trials": 25,
                "generations": 10,
                "promote_k": 3,
                "eta": 3,
                **args,
            }
            options.setdefault("profile_steps", 4)
            if phase3_alpha is None:
                phase3_alpha = 0.6
        if iterations is None:
            iterations = 3 if method else 1
        if regions is None:
            regions = 3
        if epsilon_ei is None:
            epsilon_ei = 1e-6
        region_options = dict(region_options or {})
        if pair_count is not None and save_pairs:
            raise ValueError("collection already writes paired data")
        if (pairs_from or pair_count is not None or save_pairs) and (
            mode != "real_task" or allocation is not None
        ):
            raise ValueError("paired training data require real search evaluations")

        if mode not in ("proxy", "real_task") or (mode == "proxy" and evaluator is not None):
            raise ValueError("expected an explicit proxy or real_task run")
        if allocation is not None and mode != "real_task":
            raise ValueError("evaluating a fixed allocation requires real_task")
        if phase3_alpha is not None and not 0 <= phase3_alpha <= 1:
            raise ValueError("alpha must be in [0,1]")
        root = _new_run(outdir)
        try:
            if mode == "real_task" and evaluator is None:
                evaluator = make_evaluator(self.cfg, options)
            cfg = evaluator.cfg if evaluator is not None else self.cfg
            if evaluator is not None and (evaluator.closed or evaluator.records):
                raise ValueError("each search requires a fresh evaluator")
            if allocation is not None:
                imp = Importance.neutral(cfg.num_layers)
            elif self.importance_json is not None:
                imp = Importance.from_json(self.importance_json, cfg.num_layers)
                if method and not imp.rank_measured:
                    raise ValueError("supply both bit and rank priors")
            elif evaluator is not None:
                imp = evaluator.profile()
            else:
                imp = Importance.neutral(cfg.num_layers)
            search = PhaseIEvolution(
                cfg,
                imp,
                evaluator,
                max_lowbit_fraction=self.max_lowbit_fraction,
                target_avg_bits=self.target_avg_bits,
                search_seed=search_seed,
                min_pairs=min_pairs,
            )
            known = set()
            if pairs_from or pair_count is not None or save_pairs:
                from .search.pairs import collect_pairs, protocol, read_pairs

                header = protocol(evaluator)
                search.pairs, known = read_pairs(pairs_from, header, evaluator, search.space)
                if pair_count is not None:
                    return collect_pairs(
                        root / "pair_bank.jsonl", header, evaluator, search.space, pair_count, known
                    )
            if allocation is None:
                evolution = search.run(**args)
                refiner = PhaseIIBO(search, 1.0 if phase3_alpha is None else phase3_alpha)
                best, history = refiner.run(
                    0 if phase3_alpha is None else iterations, regions, epsilon_ei, **region_options
                )
            else:
                key = freeze(allocation["q"], allocation["r"])
                if search.space.repair(*key) != key:
                    raise ValueError("fixed allocation is infeasible")
                best = search.assess(key, "fixed")
                evolution = {
                    "pareto": [best],
                    "hv_hist": [],
                    "screening": [],
                    "metric": search.metric,
                }
                history = []
            config = asdict(cfg)
            config["layer_param_bytes"] = search.mem.layer_params
            config["lora_params_per_rank"] = search.mem.lora_params_per_rank
            result = {
                "mode": mode,
                "recipe": recipe,
                "search_seed": cfg.seed if search_seed is None else search_seed,
                "method": "AutoQRA",
                "config": config,
                "prior": imp.describe(),
                "evolution_options": args,
                "refinement_options": {
                    "alpha": phase3_alpha,
                    "iterations": iterations,
                    "regions": regions,
                    "epsilon_ei": epsilon_ei,
                    **region_options,
                },
                "max_lowbit_fraction": self.max_lowbit_fraction,
                "target_avg_bits": self.target_avg_bits,
                "min_pairs": search.min_pairs,
                "imported_pairs": len(known),
                "phase2": evolution,
                "phase3_best": best,
                "phase3_history": history,
                "frontier": [search.archive[k] for k in next(search.fronts())],
            }
            if evaluator is not None:
                from .verify import verify_result

                result.update(
                    evaluation=evaluator.describe(),
                    observations=evaluator.records,
                )
                if evaluator.inputs.test is not None:
                    result["test"] = evaluator.test_selected(freeze(best["q"], best["r"]))
                    if evaluator.final_training is not None:
                        result["final_training"] = evaluator.final_training
                verify_result(result)
                if save_pairs:
                    from .search.pairs import write_promoted

                    result["exported_pairs"] = write_promoted(
                        root / "pair_bank.jsonl", header, evaluator, search.space, known
                    )
            else:
                result["observations"] = list(search.archive.values())
            _save(root, "phase2_pareto.json", evolution)
            _save(root, "result.json", result)
            return result
        finally:
            (root / "running").unlink(missing_ok=True)
