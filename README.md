# AutoQRA

AutoQRA searches for a quantization bit width and LoRA rank per decoder block. It uses short adapter training runs to screen candidates and refines promising memory–accuracy trade-offs.

[ICML 2026 paper](https://proceedings.mlr.press/v306/zhou26bm.html) · [Method](autoqra/autoqra_runner.py) · [Citation](citation.bib) · [Earlier code](https://github.com/harrysyz99/autoqra/tree/66a5de5f2372695b2a3a6bed4e4c4b647d47f1ca)

This is a standalone reference implementation. It provides method code, runnable entry points and tests. The original experiment data, checkpoints and paper results are unavailable here. Each command below computes new observations.

## Run a measured search

Use Python 3.10 or newer and a compatible PyTorch installation. A first run downloads [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) and two [MMLU](https://huggingface.co/datasets/cais/mmlu) files from Hugging Face. The model and dataset revisions are pinned in [config](autoqra/core/config.py) and [data](autoqra/training/data.py).

```bash
git clone https://github.com/changhaizhou98/AutoQRA.git
cd AutoQRA
python -m pip install -e ".[real,test]"
bash scripts/run_search_real_task.sh --device cpu --cpu_threads 4 --outdir results/first
python -m autoqra.verify results/first/result.json
python -m pytest -q
```

The shell script selects HQQ weight quantization and the lm-eval harness. Its small defaults exercise the workflow on a CPU or a single GPU. Use `--device cuda` for CUDA and `--offline` to require cached inputs. Choose a new or empty output directory each time.

For a faster reference path with groupwise round-to-nearest quantization and a native PyTorch scorer, run the module directly.

```bash
python -m autoqra --lf_eval_mode real_task --device cpu --cpu_threads 4 --preset qwen2.5-0.5b \
  --quantizer rtn --scorer native --budget_bytes 225000000 \
  --bits 2 3 4 8 --ranks 4 8 16 --steps 1 2 \
  --phase2_pop 3 --phase2_promote 2 --phase3_iterations 2 \
  --outdir results/search
```

To train the selected allocation again, supply the same model, inputs, training settings, seed and quantizer. `--allocation` reads only the bit widths and ranks. It never imports a score or weights from a prior search. Keep hardware, library versions, thread counts and matmul precision fixed when checking adapter fingerprints. Different reduction orders can change the weights even with the same seed. The run records the PyTorch thread count and matmul precision under `evaluation`.

```bash
python -m autoqra --lf_eval_mode real_task --device cpu --cpu_threads 4 --preset qwen2.5-0.5b \
  --quantizer rtn --scorer native --budget_bytes 225000000 \
  --bits 2 3 4 8 --ranks 4 8 16 --steps 1 2 \
  --allocation results/search/result.json --outdir results/replay
```

## How the method works

1. [Calibration](autoqra/training/profile.py) measures a gradient-weighted squared quantization residual for each block. The rank prior sums the leading eight squared singular values of the mean projection gradients during a short disposable adapter probe. These priors guide proposals and budget repair.
2. [Global search](autoqra/search/phase2_evolution.py) applies sensitivity-guided and budget-coupled mutations. An increasing `--steps` ladder controls successive halving. Early promotions use measured accuracy. When at least four paired observations with varying final accuracy are available, a Huber regression screens candidates for promotion only.
3. [Local refinement](autoqra/search/phase3_bo.py) fits a Matérn-5/2 Gaussian process in standardized ordinal coordinates. It searches discrete neighborhoods around diverse frontier points, evaluates the proposal with highest expected improvement and adjusts the corresponding radius.

The CLI keeps the historical `phase2_` and `phase3_` argument names for global search and local refinement, respectively. These correspond to phases I and II in the ICML paper.

The search uses the highest training budget for every new point selected by Bayesian refinement. A candidate becomes eligible for the measured frontier only after training and validation succeed. If an evaluation fails, the exception propagates and the run writes no selected result.

### Evaluation protocol

- The example uses four MMLU development questions for validation and the next four for supervised training. It scores four separate MMLU test questions once, after selection. These tiny slices check the code path. They cannot support benchmark comparisons.
- `--train_size`, `--validation_size` and `--test_size` change the slice sizes. `--dataset gsm8k` uses [GSM8K](https://huggingface.co/datasets/openai/gsm8k) training answers while retaining MMLU evaluation. Use local inputs for other tasks.
- Each optimizer step uses one example, cycling in file order. Only completion tokens contribute to cross-entropy. The backbone is frozen. Each projection has a seeded, trainable FP32 LoRA pair with multiplier `--scale`. Promoted candidates resume their own parameters, AdamW state and data cursor.
- For each question the scorer sums the conditional log probabilities of the continuation tokens. The highest sum wins, with ties going to the earliest option. The reported accuracy is the fraction of correct answers. `lm_eval` uses `HFLM.loglikelihood` on the active adapted model. This short prompt protocol differs from a full harness benchmark run.
- `--phase3_alpha` weights min-max normalized validation accuracy against normalized logical storage. Higher values favor accuracy. The selected configuration carries both the measured accuracy and a separate utility.

### Inputs and memory

For your own data, provide all three flags `--train_file`, `--validation_file` and `--test_file`. Use JSONL with globally unique string IDs and disjoint prompts. The training field `answer` is text. On the other splits, `choices` contains literal continuations and `answer` is a zero-based index. Include the options in the prompt when the completions are letters. For example, one training record and one validation record could look like this.

```jsonl
{"id":"train-1","prompt":"Complete the sequence 1 2 3","answer":" 4"}
{"id":"val-1","prompt":"Which is a prime? A. 4 B. 5\nAnswer:","choices":[" A"," B"],"answer":1}
```

Keep leading spaces on completions and avoid trailing whitespace on prompts. The loader rejects ambiguous token boundaries and overlength examples. Set `--max_length` explicitly when needed.

`--preset qwen3-4b` selects Qwen3-4B. `--model_path` accepts a local model or a Hub ID for dense Llama/Qwen-style causal LMs with separate attention `q/k/v/o` and MLP `gate/up/down` projections. The group size must divide each input width. The real runner inspects all seven projections per decoder block.

`--budget_bytes` limits the logical size of these searched weights, their scales and offsets, and LoRA matrices. Each group is charged two 16-bit metadata values and adapter storage assumes 16 bits per parameter. Bit width 16 keeps the original weight. Fixed layers, packing padding, temporary tensors, optimizer states and activation memory are excluded. The portable implementation reconstructs dense weights for computation and retains the base model. Actual RAM or VRAM requirements can be substantially higher.

### Inspect the result

`result.json` stores the acquisition history, the per-candidate training losses, validation choices, model and data identifiers, selected allocation and held-out predictions. `phase2_pareto.json` contains the frontier before refinement. Keep outputs private if labels or identifiers are sensitive.

| Field | Meaning |
| --- | --- |
| `plow` | Validation accuracy after an intermediate number of optimizer steps |
| `phigh` | Validation accuracy after the final configured number of steps |
| `test.accuracy` | Accuracy of the selected adapter on the held-out split |
| `expected_improvement` | A proposal statistic from the Gaussian process |
| `proxy_score` | Deterministic resource coverage in proxy-only mode |

The verifier recomputes predictions and accuracies from logged likelihoods, checks promotion histories and matches the selected adapter fingerprint to the held-out run. It tests internal consistency. Independent verification of model execution requires rerunning the evaluation.

## Search without a model

```bash
python -m pip install -e ".[test]"
bash scripts/run_search.sh --outdir results/proxy
```

Proxy mode starts with uniform priors unless `--importance_json` is supplied. It checks search mechanics without training or measuring a task. The output uses `proxy_score` and contains no `phigh` or test score. Older code could add random noise to a proxy and label it as high fidelity. Those historical values cannot be used as measured accuracy.

An optional profile may provide `backbone_metric_per_layer` and `lora_metric_per_layer` as complete dictionaries with zero-based string keys. The legacy `loss` format requires all seven projection values for every block. The reader averages them per block and explicitly marks the rank signal as unavailable. A neutral rank prior is used in that case. Omit `--importance_json` in real mode for fresh calibration.

[MIT license](LICENSE)
