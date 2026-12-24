"""Score each candidate continuation on the current adapted model."""

from __future__ import annotations

import math

import torch

from ..training.data import encode_example, encode_pair


def logits(model, sequence, count):
    ids = torch.tensor([sequence], dtype=torch.long, device=model.device)
    return model(input_ids=ids, use_cache=False, logits_to_keep=count).logits[0, -count:].float()


def training_loss(model, sample):
    prefix, answer = sample
    y = logits(model, prefix + answer[:-1], len(answer))
    return torch.nn.functional.cross_entropy(y, torch.tensor(answer, device=y.device))


def _native(model, pairs):
    if all(len(answer) == 1 for _, answer in pairs):
        logp = logits(model, pairs[0][0], 1)[0].log_softmax(-1)
        return logp[[answer[0] for _, answer in pairs]].tolist()
    return [-float(training_loss(model, pair)) * len(pair[1]) for pair in pairs]


def summarize(rows, values):
    records = []
    for row, scores in zip(rows, values, strict=True):
        if len(scores) != len(row["choices"]) or not all(math.isfinite(v) for v in scores):
            raise ValueError("incomplete or nonfinite log likelihoods")
        if any(v > 1e-5 for v in scores):
            raise ValueError("expected log probabilities")
        prediction = max(range(len(scores)), key=scores.__getitem__)
        records.append(
            {
                "id": row["id"],
                "prediction": prediction,
                "answer": row["answer"],
                "loglikelihoods": scores,
            }
        )
    if not records:
        raise ValueError("cannot score an empty split")
    correct = sum(r["prediction"] == r["answer"] for r in records)
    nll = -sum(r["loglikelihoods"][r["answer"]] for r in records) / len(records)
    return {
        "correct": correct,
        "total": len(records),
        "accuracy": correct / len(records),
        "mean_answer_nll": nll,
        "items": records,
    }


def objective(metrics, metric):
    if metric == "choice_accuracy":
        return metrics["accuracy"]
    if metric == "negative_nll":
        return -metrics["token_nll"] if "token_nll" in metrics else -metrics["mean_answer_nll"]
    raise ValueError("unknown validation metric")


class ChoiceScorer:
    def __init__(self, model, tokenizer, max_length, backend):
        self.model, self.tokenizer, self.max_length = model, tokenizer, max_length
        self.backend = backend
        if backend == "lm_eval":
            from lm_eval.models.huggingface import HFLM

            self.harness = HFLM(
                pretrained=model,
                tokenizer=tokenizer,
                backend="causal",
                device=str(model.device),
                batch_size=1,
                add_bos_token=False,
                max_length=max_length,
                softmax_dtype="float32",
            )
        elif backend != "native":
            raise ValueError("expected native or lm_eval scoring")

    def _text(self, rows):
        if self.backend != "native":
            raise ValueError("use native scoring with text or completion evaluation data")
        items = []
        for row in rows:
            sample = encode_example(self.tokenizer, row, self.max_length)
            count = len(sample[1])
            nll = float(training_loss(self.model, sample)) * count
            if not math.isfinite(nll) or nll < 0:
                raise ValueError("nonfinite or negative token loss")
            items.append({"id": row["id"], "tokens": count, "nll": nll})
        tokens = sum(r["tokens"] for r in items)
        return {
            "items": items,
            "total": len(items),
            "tokens": tokens,
            "token_nll": sum(r["nll"] for r in items) / tokens,
        }

    @torch.inference_mode()
    def __call__(self, rows):
        self.model.eval()
        if "choices" not in rows[0]:
            return self._text(rows)
        values = []
        for row in rows:
            pairs = [
                encode_pair(self.tokenizer, row["prompt"], suffix, self.max_length)
                for suffix in row["choices"]
            ]
            if len({tuple(answer) for _, answer in pairs}) != len(pairs):
                raise ValueError("choices have identical tokenizations")
            if self.backend == "native":
                scores = _native(self.model, pairs)
            else:
                from lm_eval.api.instance import Instance

                requests = [
                    Instance(
                        request_type="loglikelihood",
                        doc={},
                        arguments=(row["prompt"], choice),
                        idx=i,
                    )
                    for i, choice in enumerate(row["choices"])
                ]
                scores = [
                    float(val) for val, _ in self.harness.loglikelihood(requests, disable_tqdm=True)
                ]
            values.append(scores)
        return summarize(rows, values)
