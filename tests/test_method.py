"""Method-level checks on a small causal LM. No network or archived scores."""

import json
from dataclasses import replace

import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")

from autoqra.cli import main
from autoqra.evaluation.real_task import RealTaskEvaluator
from autoqra.verify import verify_result


def write_rows(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return str(path)


def arguments(assets, tmp_path):
    _, model, tok, inputs = assets
    folder = tmp_path / "base"
    model.save_pretrained(folder)
    tok.save_pretrained(folder)
    return [
        "--recipe",
        "method",
        "--model_path",
        str(folder),
        "--offline",
        "--device",
        "cpu",
        "--quantizer",
        "rtn",
        "--bits",
        "2",
        "4",
        "8",
        "--ranks",
        "2",
        "4",
        "--group_size",
        "8",
        "--train_file",
        write_rows(tmp_path / "train", inputs.train),
        "--calibration_file",
        write_rows(tmp_path / "cal", [{"text": "train 2 A B"}, {"text": "train 3 A B"}]),
        "--validation_file",
        write_rows(tmp_path / "valid", [{"text": "dev 1 A B"}, {"text": "dev 0 C"}]),
        "--batch_size",
        "2",
        "--seed",
        "5",
        "--budget_bytes",
        "9500",
        "--max_avg_bits",
        "6",
    ]


def test_epoch_tail_and_optimizer_cursor_survive_promotion(assets):
    cfg, model, tok, data = assets
    rows = [*data.train, {"id": "c", "prompt": "train 2", "answer": " C A"}]
    data = replace(data, train=rows)

    def evaluator():
        return RealTaskEvaluator(
            cfg, model, tok, data, steps=[1, 3, 5], shuffle=True, batch_size=2, lora_alpha=16
        )

    key = ((4, 8), (2, 4))
    staged = evaluator()
    for step in staged.steps:
        promoted = staged.measure(key, step, "screen")
    continuous = evaluator().measure(key, 5, "fixed")
    assert promoted["train_losses"] == continuous["train_losses"]
    assert promoted["adapter_sha256"] == continuous["adapter_sha256"]
    assert promoted["validation"] == continuous["validation"]


def test_method_requires_explicit_data_and_training_budget(tmp_path):
    with pytest.raises(ValueError, match="local training"):
        main(["--recipe", "method", "--outdir", str(tmp_path / "empty")])
    assert not (tmp_path / "empty").exists()


def test_measured_pair_bank_and_method_search(assets, tmp_path):
    args = [*arguments(assets, tmp_path), "--steps", "1", "2", "4", "--profile_steps", "2"]
    path = tmp_path / "paired"
    main([*args, "--collect_pairs", "12", "--search_seed", "22", "--outdir", str(path)])
    bank = path / "pair_bank.jsonl"
    lines = bank.read_text().splitlines()
    assert len(lines) == 13 and "test" not in json.loads(lines[0])["evaluation"]["data"]
    assert not (path / "result.json").exists()
    for line in lines[1:]:
        rows = json.loads(line)
        assert [r["from_steps"] for r in rows] == [0, 1, 2]
        assert len({(tuple(r["q"]), tuple(r["r"])) for r in rows}) == 1
        assert all(r["train_losses"] == rows[-1]["train_losses"][: r["steps"]] for r in rows)
    out = tmp_path / "selected"
    test = write_rows(tmp_path / "test", assets[-1].test)
    main(
        [
            *args,
            "--pairs_from",
            str(bank),
            "--search_seed",
            "32",
            "--low_trials",
            "6",
            "--phase2_generations",
            "2",
            "--phase2_promote",
            "1",
            "--phase2_pop",
            "3",
            "--min_pairs",
            "5",
            "--test_file",
            test,
            "--final_steps",
            "5",
            "--outdir",
            str(out),
        ]
    )
    result = json.loads((out / "result.json").read_text())
    assert result["imported_pairs"] == 12
    assert result["evaluation"]["search_split"] == "train"
    screening = result["phase2"]["screening"]
    assert [row["steps"] for row in screening] == [1, 2, 1, 2]
    assert all(row["method"] == "paired_huber" and row["pairs_used"] >= 5 for row in screening)
    assert [sum(row["promoted"]) for row in screening] == [2, 1, 2, 1]
    assert result["phase3_history"]
    assert verify_result(result) == 2 + len(result["phase3_history"])
    for point in [*result["frontier"], result["phase3_best"]]:
        record = next(
            r for r in result["observations"] if r["adapter_sha256"] == point["adapter_sha256"]
        )
        assert record["steps"] == 4 and point["phigh"] == -record["validation"]["token_nll"]
    assert result["test"]["adapter_sha256"] == result["final_training"]["adapter_sha256"]
    with pytest.raises(ValueError, match="protocol"):
        main([*args, "--lr", "0.03", "--pairs_from", str(bank), "--outdir", str(tmp_path / "bad")])
    modified = json.loads(lines[1])
    modified[-1]["phigh"] += 1
    bank.write_text(lines[0] + "\n" + json.dumps(modified) + "\n")
    with pytest.raises(ValueError, match="score disagrees"):
        main([*args, "--pairs_from", str(bank), "--outdir", str(tmp_path / "invalid")])


def test_online_cold_start_and_reusing_only_promoted_data(assets, tmp_path):
    args = [
        *arguments(assets, tmp_path),
        "--steps",
        "1",
        "3",
        "--profile_steps",
        "1",
        "--phase2_generations",
        "2",
        "--low_trials",
        "5",
        "--phase2_promote",
        "2",
        "--phase3_iterations",
        "0",
        "--min_pairs",
        "2",
    ]
    root = tmp_path / "first"
    main([*args, "--save_pairs", "--outdir", str(root)])
    out = json.loads((root / "result.json").read_text())
    assert "test" not in out and verify_result(out) == 4
    first, second = out["phase2"]["screening"]
    assert first["method"] == "measured_low" and first["pairs_used"] == 0
    assert second["method"] == "paired_huber" and second["pairs_used"] == 2
    assert out["exported_pairs"] == 4
    bank = root / "pair_bank.jsonl"
    assert len(bank.read_text().splitlines()) == 5
    more = tmp_path / "additional"
    main(
        [
            *args,
            "--pairs_from",
            str(bank),
            "--search_seed",
            "84",
            "--collect_pairs",
            "2",
            "--outdir",
            str(more),
        ]
    )

    def keys(p):
        rows = [json.loads(line)[0] for line in p.read_text().splitlines()[1:]]
        return {(tuple(r["q"]), tuple(r["r"])) for r in rows}

    assert keys(bank).isdisjoint(keys(more / "pair_bank.jsonl"))
