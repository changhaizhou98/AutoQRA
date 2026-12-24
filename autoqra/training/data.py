"""JSONL calibration, training and evaluation data, plus small public test fixtures."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

MMLU = "c30699e8356da336a370243923dbaf21066bb9fe"
GSM8K = "740312add88f781978c0658806c59bc2815b9866"


@dataclass(frozen=True)
class Inputs:
    train: list[dict]
    validation: list[dict]
    test: list[dict] | None
    source: dict
    calibration: list[dict] | None = None

    def __post_init__(self):
        prompts, identifiers = {}, set()
        for split in ("train", "calibration", "validation", "test"):
            rows = getattr(self, split)
            if rows is None and split in ("test", "calibration"):
                continue
            if not rows:
                raise ValueError(f"empty {split} split")
            for row in rows:
                if not isinstance(row, dict):
                    raise TypeError(f"expected objects in {split}")
                key = row.get("id")
                if not isinstance(key, str) or not key.strip() or key in identifiers:
                    raise ValueError("expected unique string IDs across splits")
                identifiers.add(key)
                raw = "text" in row
                prompt = row.get("text" if raw else "prompt")
                if (
                    not isinstance(prompt, str)
                    or not prompt.strip()
                    or (not raw and prompt != prompt.rstrip())
                ):
                    raise ValueError("use nonempty text or a prompt without trailing whitespace")
                canonical = " ".join(prompt.casefold().split())
                if canonical in prompts and (
                    prompts[canonical] != split or split in ("validation", "test")
                ):
                    raise ValueError("duplicate prompt within or across splits")
                prompts[canonical] = split
                if raw:
                    if any(k in row for k in ("answer", "prompt", "choices")):
                        raise ValueError("use text alone for causal language modeling")
                    continue
                target = row.get("answer")
                if "choices" not in row:
                    if not isinstance(target, str) or not target.strip():
                        raise ValueError("expected a text completion")
                else:
                    choices = row["choices"]
                    if (
                        split in ("calibration", "train")
                        or not isinstance(choices, list)
                        or len(choices) < 2
                        or not all(isinstance(c, str) and c.strip() for c in choices)
                        or len(set(choices)) != len(choices)
                        or type(target) is not int
                        or not 0 <= target < len(choices)
                    ):
                        raise ValueError(
                            "expected distinct choices and a zero-based integer answer"
                        )
            if len({"choices" in row for row in rows}) != 1:
                raise ValueError("do not mix choices and free text within an evaluation split")

    def describe(self):
        def describe_split(rows):
            encoded = json.dumps(rows, sort_keys=True, ensure_ascii=False).encode()
            return {"count": len(rows), "sha256": hashlib.sha256(encoded).hexdigest()}

        return {
            "source": self.source,
            **{
                s: describe_split(getattr(self, s))
                for s in ("train", "validation", "test", "calibration")
                if getattr(self, s) is not None
            },
        }


def local_inputs(train, validation, test=None, calibration=None):
    def read(path, split):
        if path is None:
            return None
        rows = []
        with Path(path).open(encoding="utf-8") as f:
            for i, line in enumerate(f, 1):
                if not line.strip():
                    continue
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise TypeError(f"expected objects in {split}")
                row.setdefault("id", f"{split}-{i}")
                if "instruction" in row and "output" in row and "prompt" not in row:
                    prompt = row["instruction"].strip()
                    extra = (row.get("input") or "").strip()
                    if extra:
                        prompt += "\n" + extra
                    row = {
                        "id": row["id"],
                        "prompt": prompt + "\nResponse:",
                        "answer": " " + row["output"].strip(),
                    }
                rows.append(row)
        return rows

    return Inputs(
        read(train, "train"),
        read(validation, "validation"),
        read(test, "test"),
        {"format": "jsonl"},
        read(calibration, "calibration"),
    )


def encode_example(tokenizer, row, max_length):
    if "text" not in row:
        return encode_pair(tokenizer, row["prompt"], row["answer"], max_length)
    tokens = tokenizer.encode(row["text"], add_special_tokens=False)
    if not 2 <= len(tokens) <= max_length:
        raise ValueError(f"split raw text into samples of 2 to {max_length} tokens")
    return tokens[:1], tokens[1:]


def public_inputs(dataset="mmlu", train_size=4, validation_size=4, test_size=4, offline=False):
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    if min(train_size, validation_size, test_size) < 1:
        raise ValueError("every split needs at least one example")

    def read(repo, revision, subset, split, n):
        path = hf_hub_download(
            repo,
            f"{subset}/{split}-00000-of-00001.parquet",
            revision=revision,
            repo_type="dataset",
            local_files_only=offline,
        )
        table = pq.read_table(path)
        if len(table) < n:
            raise ValueError(f"requested more than {len(table)} rows from {repo}/{split}")
        return table.slice(0, n).to_pylist()

    def mmlu(split, n):
        rows = read("cais/mmlu", MMLU, "all", split, n)
        result = []
        for i, row in enumerate(rows):
            options = "\n".join(
                f"{label}. {text}" for label, text in zip("ABCD", row["choices"], strict=True)
            )
            result.append(
                {
                    "id": f"mmlu-{split}-{i}",
                    "prompt": f"{row['question']}\n{options}\nAnswer:",
                    "choices": [" A", " B", " C", " D"],
                    "answer": row["answer"],
                }
            )
        return result

    dev = mmlu("dev", validation_size + (train_size if dataset == "mmlu" else 0))
    source = {
        "validation": "cais/mmlu all/dev",
        "test": "cais/mmlu all/test",
        "mmlu_revision": MMLU,
    }
    if dataset == "mmlu":
        train = [
            {"id": row["id"], "prompt": row["prompt"], "answer": row["choices"][row["answer"]]}
            for row in dev[validation_size:]
        ]
        source["train"] = "cais/mmlu all/dev after validation slice"
    elif dataset == "gsm8k":
        rows = read("openai/gsm8k", GSM8K, "main", "train", train_size)
        train = [
            {
                "id": f"gsm8k-train-{i}",
                "prompt": row["question"] + "\nAnswer:",
                "answer": " " + row["answer"],
            }
            for i, row in enumerate(rows)
        ]
        source.update(train="openai/gsm8k main/train", gsm8k_revision=GSM8K)
    else:
        raise ValueError("expected mmlu or gsm8k")
    return Inputs(train, dev[:validation_size], mmlu("test", test_size), source)


def encode_pair(tokenizer, prompt, suffix, max_length):
    """Ensure the log likelihood covers exactly the intended continuation."""
    prefix = tokenizer.encode(prompt, add_special_tokens=False)
    whole = tokenizer.encode(prompt + suffix, add_special_tokens=False)
    tail = whole[len(prefix) :]
    if not prefix or not tail or whole[: len(prefix)] != prefix:
        raise ValueError("ambiguous token boundary. Move whitespace to the completion")
    if len(whole) > max_length:
        raise ValueError(f"sequence has {len(whole)} tokens, exceeding max_length={max_length}")
    return prefix, tail
