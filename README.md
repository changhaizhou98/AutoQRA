# AutoQRA

AutoQRA searches for a quantization bit width and LoRA rank per decoder block. It uses short adapter training runs to screen candidates and refines promising memory–accuracy trade-offs.

[ICML 2026 paper](https://proceedings.mlr.press/v306/zhou26bm.html) · [Method](autoqra/autoqra_runner.py) · [Citation](citation.bib) · [Earlier code](https://github.com/harrysyz99/autoqra/tree/66a5de5f2372695b2a3a6bed4e4c4b647d47f1ca)

This repository implements Sections 3.1–3.3 and the search procedures in Appendices B and C. It includes code and tests only. Original training data, search traces and checkpoints are unavailable here. Running it produces new measurements.

## Run AutoQRA

Install with Python 3.10+ and a compatible PyTorch build. Prepare local JSONL inputs and use a new or empty output directory for each command.

```bash
git clone https://github.com/changhaizhou98/AutoQRA.git
cd AutoQRA
python -m pip install -e ".[real,test]"
```

### Prepare matched training observations

The promotion model learns from the performance of **the same allocation** after different numbers of optimizer updates. More instruction examples improve the training data available to an adapter. More distinct allocations measured through the last step supply the regression targets for the promotion model. These are separate quantities.

The following Bash example uses a local Qwen2.5-3B checkpoint. The step ladder, byte budget, learning rate, batch size and number of pairs are examples. Adjust them for your data and compute budget. Collecting 300 pairs requires training 300 allocations through the last rung and can be expensive.

```bash
settings=(
  --recipe method --model_path ./models/Qwen2.5-3B --device cuda
  --train_file data/train.jsonl --validation_file data/validation.jsonl
  --calibration_file data/calibration.jsonl --profile_steps 4
  --quantizer hqq --bits 2 4 8 --ranks 4 8 16
  --budget_bytes 1600000000 --max_avg_bits 4
  --steps 16 64 256 --batch_size 4 --lr 2e-4 --max_length 1024 --seed 42
)
python -m autoqra "${settings[@]}" --search_seed 5 \
  --collect_pairs 300 --outdir results/pairs
```

[Collection](autoqra/search/pairs.py) samples distinct feasible allocations, trains each through every rung and writes the measurements to `pair_bank.jsonl`. Each trajectory is flushed as it completes. No test split is needed. A change to `--search_seed` changes proposals while keeping the adapter initialization and training order fixed.

### Search and evaluate

```bash
python -m autoqra "${settings[@]}" --search_seed 7 \
  --pairs_from results/pairs/pair_bank.jsonl --save_pairs \
  --test_file data/test.jsonl --final_epochs 1 --outdir results/search
python -m autoqra.verify results/search/result.json
```

The initial collection is optional. Omit `--pairs_from` for a cold start. `--save_pairs` exports new, fully promoted trajectories for later searches. Pass one or more disjoint files to `--pairs_from` for another search or collection. Imports check the model and tokenizer, training and validation data, scoring and training settings, feasibility, step continuity and recorded likelihoods. Imported observations train the promotion models only.

Omit `--test_file` and `--final_epochs` to finish after allocation selection. With a test file alone, the selected highest-rung adapter is tested once. With `--final_epochs` or `--final_steps`, the selected allocation gets fresh instruction tuning before the single test evaluation. To replay an allocation, pass `--allocation results/search/result.json` without pair options. Only `q` and `r` are reused.

## Algorithm

1. **Separate sensitivities** ([Eqs. 24–26](autoqra/training/profile.py)). On the frozen backbone, average the elementwise squared per-example gradients weighted by squared minimum-precision residuals. For the rank signal, run a separate short adapter probe on training data, average each projection's gradients, then sum the squares of its top eight singular values. Normalize each signal across layers. Without a separate calibration file, the Fisher estimate uses the first training examples. `--calibration_samples` controls that sample count.
2. **Feasible proposals** ([Eqs. 6–9](autoqra/search/operators.py)). Greedily fill a minimum allocation with sensitivity-guided upgrades under the byte budget. Perturb this prototype to initialize the population. Use a sensitivity-weighted one-step edit or an upward edit compensated across layers. Repair uses the least sensitivity per saved byte. The reference greedy fill values the next ordinal upgrade by sensitivity divided by the step index and incremental bytes.
3. **Multi-fidelity search** ([Phase I](autoqra/search/phase2_evolution.py)). Every rung in `--steps` is a cumulative optimizer step count. Promoted runs resume their own adapter weights, AdamW moments and data cursor. Only measured last-rung performance and storage enter NSGA-II survival, the feasible Pareto front and the hypervolume stopping criterion.
4. **Promotion model** ([Eq. 10](autoqra/search/screening.py)). At each lower rung, fit a separate L2-regularized Huber regressor to the last-rung measurements using the current score, log storage and ordinal bit/rank coordinates. Standardization uses training pairs only. Exclude the candidates currently being ranked. Add newly completed pairs after the generation. Predicted scores decide promotion only.
5. **Local refinement** ([Phase II](autoqra/search/phase3_bo.py)). Initialize diverse regions from all measured high-fidelity points. Optimize `α P̂ − (1 − α) M̂` with `--phase3_alpha`. Freeze min–max scales from Phase I for comparable incumbent values. Refit a Matérn-5/2 Gaussian process by marginal likelihood and maximize expected improvement across repaired neighborhoods. Measure the chosen candidate at the last rung. Only its region adapts, and its center moves only on a strict global improvement.

### Search settings

| Control | Default in `--recipe method` |
| --- | --- |
| Lowest-rung candidates, retained population | `--low_trials 25 --phase2_pop 12` |
| Generations, pruning factor, final promotions | `--phase2_generations 10 --eta 3 --phase2_promote 3` |
| Hypervolume stopping | `--hv_tolerance 1e-4 --hv_patience 3` |
| Local search | `--phase3_iterations 3 --regions 3 --region_samples 10 --region_limit 5` |
| Radius and diversity in atomic ladder steps | `--radius 1 --min_radius 1 --max_radius 4 --diversity 2` |

The defaults interpret Appendix C.1's 25 low-fidelity and 3 high-fidelity evaluations as one halving schedule per generation. Retained population size is independent of the number screened. The implementation uses `ceil(n / η)` at intermediate rungs and the specified promotion count at the last transition, subject to available distinct candidates. The hypervolume reference, GP parameter grid, thresholds and radii are implementation choices.

By default, a rung needs `2L + 3` distinct eligible pairs for `L` layers, one per regression coefficient including the intercept. This is an implementation choice. With too few pairs or constant observed targets, ranking uses measured lower-rung performance. **A cold 10-generation run promoting 3 candidates per generation can supply at most 27 pairs before its final generation.** A 36-layer model needs 75 under this rule. Accumulate observations across searches or collect them beforehand. `--min_pairs` controls this threshold. Inspect `phase2.screening` for the source, available and used counts, ranking values and actual promotions at each rung.

## Local inputs

Use one JSON object per line. Prompts must be disjoint across splits. String IDs are optional and must be globally unique when supplied. The following records illustrate separate files.

```jsonl
{"id":"cal-1","text":"A calibration document with several tokens."}
{"id":"train-1","prompt":"Complete the sequence 1 2 3","answer":" 4"}
{"id":"dev-1","prompt":"The capital of Portugal is","answer":" Lisbon"}
{"id":"test-1","prompt":"Which is a prime? A. 4 B. 5\nAnswer:","choices":[" A"," B"],"answer":1}
```

- Raw `text` trains or scores all tokens following the first token. For `prompt` and `answer`, only the completion contributes to the loss. Alpaca-style `instruction`, optional `input` and `output` fields are also accepted. Keep whitespace on the completion side and split long texts into sequences within `--max_length`. Ambiguous boundaries and overlength examples raise errors.
- Validation and test files may contain text completions or multiple-choice questions, with one format per file. Text evaluation uses native token-weighted negative log likelihood (NLL). Multiple-choice labels are zero-based. Each choice is scored by summed conditional log likelihood. The highest wins. `--scorer lm_eval` calls `HFLM.loglikelihood` for choices on the active adapted model.
- The default search score is `choice_accuracy` for questions and `negative_nll` for text. Use `--metric negative_nll` to maximize the mean correct-answer log likelihood on choices. `plow` and `phigh` are measured validation scores at an intermediate rung and the last rung, respectively.
- `--batch_size` is the number of examples accumulated per optimizer update, using a token-weighted mean and a short last batch. In method runs the example order is shuffled reproducibly each epoch. `--seed` fixes initialization and data order. `--search_seed` can vary proposal sampling independently.

## Storage and outputs

The implementation supports dense Llama/Qwen-style Transformers models with separate attention `q/k/v/o` and MLP `gate/up/down` projections. Use `--model_path` for a local checkpoint or Hub model ID and `--revision` for a specific revision. Each input width must be divisible by `--group_size`. The model supplies the exact projection shapes.

`--budget_bytes` covers the searched weights, two 16-bit metadata values per quantization group and 16-bit adapter storage. Bit width 16 retains the original weight without quantization metadata. `--max_avg_bits` optionally limits the mean block bit width as well. The portable reference path retains a frozen model, reconstructs dense quantized projections and trains FP32 adapters. Fixed layers, packing padding, caches, gradients, optimizer state and activations can make actual RAM or VRAM usage substantially higher than the storage objective.

`result.json` records model and input identifiers, validation measurements, training histories, the frontier, `phase3_best` and any held-out evaluation. `phase2_pareto.json` contains the frontier before refinement. The output names preserve the earlier API. The verifier recomputes metrics, checks training histories and matches selected configurations to measured outcomes. It checks internal consistency. Independent validation of execution requires rerunning the method. Keep files private if identifiers or labels are sensitive.

## Installation checks

```bash
bash scripts/run_search_real_task.sh --device cpu --cpu_threads 4 \
  --budget_bytes 225000000 --outdir results/smoke
python -m autoqra.verify results/smoke/result.json
python -m pytest -q
```

The script explicitly selects `--recipe smoke`, HQQ and lm-eval. It downloads pinned revisions of [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) and [MMLU](https://huggingface.co/datasets/cais/mmlu), or uses cached files with `--offline`. It uses four development questions each for validation and training and four separate test questions. This is a wiring check with too few examples for a performance comparison.

`bash scripts/run_search.sh` is a model-free operator check. It emits deterministic `proxy_score` resource coverage only. Historical proxy values with random noise cannot be interpreted as measured accuracy.
