"""Exercise real forward/backward and scoring offline on a tiny, untrained LM."""

import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit

from autoqra import AutoQRA, AutoQRAConfig, RealTaskEvaluator
from autoqra.cli import main
from autoqra.evaluation.likelihood import ChoiceScorer, summarize
from autoqra.training.data import Inputs, encode_pair
from autoqra.training.quantize import quantize, reconstruct
from autoqra.verify import verify_result


@pytest.fixture
def assets():
    vocab = {
        s: i
        for i, s in enumerate(
            [
                "unk",
                "pad",
                "end",
                "train",
                "dev",
                "test",
                "A",
                "B",
                "C",
                "D",
                "0",
                "1",
                "2",
                "3",
                "4",
                "5",
            ]
        )
    }
    raw = Tokenizer(WordLevel(vocab, unk_token="unk"))
    raw.pre_tokenizer = WhitespaceSplit()
    tokenizer = transformers.PreTrainedTokenizerFast(
        tokenizer_object=raw, unk_token="unk", pad_token="pad", eos_token="end"
    )
    cfg = transformers.LlamaConfig(
        vocab_size=len(vocab),
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=64,
        pad_token_id=1,
        eos_token_id=2,
        tie_word_embeddings=False,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(13)
        model = transformers.LlamaForCausalLM(cfg).eval()

    def examples(name, n):
        return [
            {
                "id": f"{name}{i}",
                "prompt": f"{name} {i}",
                "choices": [" A", " B", " C"],
                "answer": i % 3,
            }
            for i in range(n)
        ]

    inputs = Inputs(
        [
            {"id": "a", "prompt": "train 0", "answer": " A B"},
            {"id": "b", "prompt": "train 1", "answer": " B"},
        ],
        examples("dev", 3),
        examples("test", 2),
        {"format": "test_fixture"},
    )
    search = AutoQRAConfig(2, [2, 4, 8], [2, 4], group_size=8, seed=5)
    return search, model, tokenizer, inputs


@pytest.mark.parametrize("backend", ["rtn", "hqq"])
def test_real_quantization_including_eight_bit(backend):
    if backend == "hqq":
        pytest.importorskip("hqq")
    w = torch.randn(32, 16, generator=torch.Generator().manual_seed(11))
    for bits in (2, 3, 4, 5, 6, 8):
        codes, meta = quantize(w, bits, 16, backend)
        result = reconstruct(codes, meta, w.dtype)
        assert result.shape == w.shape and torch.isfinite(result).all()
        assert not torch.equal(result, w)
        assert not codes.is_floating_point()
        assert (result - w).abs().mean() < w.abs().mean()
    assert torch.equal(reconstruct(*quantize(w, 16, 16, backend), w.dtype), w)


def test_promotion_is_identical_to_continuous_training(assets):
    _cfg, model, _tokenizer, _data = assets
    before = {k: v.clone() for k, v in model.state_dict().items()}
    key = ((4, 8), (2, 4))
    ev = RealTaskEvaluator(*assets, steps=[1, 2, 3])
    for step in (1, 2, 3):
        row = ev.measure(key, step, "train")
        assert row["from_steps"] == step - 1
        assert len(row["train_losses"]) == step
    assert len({r["adapter_sha256"] for r in ev.records}) == 3
    independent = RealTaskEvaluator(*assets, steps=[1, 2, 3])
    replay = independent.measure(key, 3, "fixed")
    assert replay["adapter_sha256"] == row["adapter_sha256"]
    assert replay["validation"] == row["validation"]
    assert all(torch.equal(v, before[k]) for k, v in model.state_dict().items())
    selected = ev.test_selected(key)
    assert selected["adapter_sha256"] == row["adapter_sha256"]
    with pytest.raises(ValueError):
        ev.test_selected(key)
    with pytest.raises(ValueError):
        ev.measure(key, 1, "screen")


def test_whole_search_has_actual_measurements_in_refinement(assets, tmp_path, monkeypatch):
    def no_noise(*args, **kwargs):
        raise AssertionError("unexpected score perturbation")

    monkeypatch.setattr(np.random, "normal", no_noise)
    ev = RealTaskEvaluator(*assets, steps=[1, 2, 3], profile_steps=2)
    cfg, _model, _, data = assets
    calls = []
    score = ev.score

    def traced(rows):
        calls.append(rows)
        return score(rows)

    ev.score = traced
    traced.backend = score.backend
    run = AutoQRA(cfg)
    result = run.run(
        tmp_path / "real",
        {"pop_size": 4, "generations": 2, "promote_k": 1},
        0.6,
        iterations=2,
        evaluator=ev,
    )
    observations = result["observations"]
    assert result["phase3_history"]
    assert result["prior"]["source"] != "uniform_prior"
    assert calls == [data.validation] * len(observations) + [data.test]
    assert len(result["phase2"]["screening"]) == 4
    assert any(r["from_steps"] == 2 for r in observations)
    for row in observations:
        v = row["validation"]
        assert len(v["items"]) == v["total"] == len(data.validation)
        correct = sum(int(np.argmax(it["loglikelihoods"])) == it["answer"] for it in v["items"])
        assert v["correct"] == correct
        score_key = "phigh" if row["steps"] == 3 else "plow"
        assert row[score_key] == correct / v["total"]
        assert ("phigh" in row) != ("plow" in row)
    final = {r["adapter_sha256"]: r for r in observations if r["steps"] == 3}
    for entry in [*result["phase2"]["pareto"], *result["phase3_history"], result["phase3_best"]]:
        assert final[entry["adapter_sha256"]]["validation"]["accuracy"] == entry["phigh"]
    assert result["test"]["adapter_sha256"] == result["phase3_best"]["adapter_sha256"]
    assert result["test"]["total"] == len(data.test)


def test_scorer_failure_restores_model_and_leaves_no_selected_score(assets, tmp_path):
    ev = RealTaskEvaluator(*assets)
    original = assets[1].model.layers[0].self_attn.q_proj

    def fail(_):
        raise RuntimeError("evaluation failed")

    ev.score = fail
    with pytest.raises(RuntimeError, match="evaluation failed"):
        AutoQRA(assets[0]).run(tmp_path / "bad", evaluator=ev)
    assert assets[1].model.layers[0].self_attn.q_proj is original
    assert not ev.records and not (tmp_path / "bad" / "result.json").exists()


def test_input_leaks_and_invalid_scores_are_rejected(assets):
    _, _, tok, inputs = assets
    with pytest.raises(ValueError, match="duplicate prompt"):
        Inputs(inputs.train, inputs.validation, [dict(inputs.test[0], prompt="DEV  0")], {})
    with pytest.raises(ValueError):
        encode_pair(tok, "train 0", " A B", 2)
    with pytest.raises(ValueError):
        summarize(inputs.test, [[float("nan"), 0, 0]] * 2)
    with pytest.raises(ValueError):
        summarize(inputs.test, [[-1, -2, -3]])
    with pytest.raises(ValueError):
        RealTaskEvaluator(*assets, steps=[2, 2])


def test_real_cli_jsonl_runs_without_a_network(assets, tmp_path):
    cfg, model, tok, inputs = assets
    folder = tmp_path / "model"
    model.save_pretrained(folder)
    tok.save_pretrained(folder)
    args = [
        "--lf_eval_mode",
        "real_task",
        "--model_path",
        str(folder),
        "--offline",
        "--device",
        "cpu",
        "--bits",
        "2",
        "4",
        "8",
        "--ranks",
        "2",
        "4",
        "--group_size",
        "8",
        "--seed",
        str(cfg.seed),
    ]
    for split in ("train", "validation", "test"):
        path = tmp_path / (split + ".jsonl")
        path.write_text("".join(json.dumps(row) + "\n" for row in getattr(inputs, split)))
        args.extend([f"--{split}_file", str(path)])
    previous = torch.get_num_threads()
    args.extend(["--cpu_threads", "2"])
    main(args + ["--outdir", str(tmp_path / "full")])
    assert torch.get_num_threads() == previous
    path = tmp_path / "full" / "result.json"
    original = json.loads(path.read_text())
    main(args + ["--allocation", str(path), "--outdir", str(tmp_path / "fixed")])
    replay = json.loads((tmp_path / "fixed" / "result.json").read_text())
    assert len(replay["observations"]) == 1 and replay["phase3_best"]["stage"] == "fixed"
    assert torch.get_num_threads() == previous
    assert replay["evaluation"]["cpu_threads"] == original["evaluation"]["cpu_threads"] == 2
    assert replay["test"] == original["test"]
    assert verify_result(replay) == 1
    original["phase3_best"]["phigh"] += 0.01
    with pytest.raises(ValueError, match="final-step"):
        verify_result(original)
    replay["test"]["correct"] += 1
    with pytest.raises(ValueError, match="accuracy"):
        verify_result(replay)


def test_harness_matches_native_on_single_and_multi_token_choices(assets):
    pytest.importorskip("lm_eval")
    _, model, tok, inputs = assets
    rows = inputs.validation + [dict(inputs.test[0], choices=[" A B", " D C", " C D"])]
    a, b = [ChoiceScorer(model, tok, 32, backend)(rows) for backend in ("native", "lm_eval")]
    for x, y in zip(a["items"], b["items"], strict=True):
        np.testing.assert_allclose(x["loglikelihoods"], y["loglikelihoods"], rtol=1e-5, atol=1e-5)
    assert a["correct"] == b["correct"]
