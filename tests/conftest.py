"""Local tokenizer and two-block model for real training tests."""

import pytest


@pytest.fixture
def assets():
    from autoqra import AutoQRAConfig
    from autoqra.training.data import Inputs

    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import WhitespaceSplit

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
