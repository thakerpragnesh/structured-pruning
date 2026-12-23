"""Perplexity, calibration windows and the zero-shot wrapper."""
import math
import sys
import types

import pytest
import torch
import torch.nn as nn

from prunelib.transformer import (
    calibration_batches, load_text, perplexity, tokenize_corpus, zero_shot_eval,
)


class Bigram(nn.Module):
    """A language model whose next-token distribution depends only on the
    current token, so the right perplexity can be computed by hand."""

    def __init__(self, vocab=11):
        super().__init__()
        self.table = nn.Parameter(torch.randn(vocab, vocab))

    def forward(self, input_ids, **_):
        return types.SimpleNamespace(logits=self.table[input_ids])


def reference_nll(model, stream, seq_len):
    windows = stream[: len(stream) // seq_len * seq_len].reshape(-1, seq_len)
    total, count = 0.0, 0
    for row in windows:
        logp = torch.log_softmax(model.table[row[:-1]], dim=-1)
        total += -logp[torch.arange(seq_len - 1), row[1:]].sum().item()
        count += seq_len - 1
    return total / count


@pytest.fixture
def stream():
    torch.manual_seed(0)
    return torch.randint(0, 11, (1, 103))


def test_perplexity_matches_a_hand_computed_value(stream):
    model = Bigram()
    result = perplexity(model, stream, seq_len=10)
    expected = reference_nll(model, stream[0], 10)
    assert result.windows == 10 and result.tokens == 10 * 9
    assert result.nll == pytest.approx(expected, rel=1e-6)
    assert result.perplexity == pytest.approx(math.exp(expected), rel=1e-6)


def test_the_ragged_tail_is_dropped_and_max_windows_truncates(stream):
    model = Bigram()
    assert perplexity(model, stream, seq_len=10).windows == 10  # 103 // 10, tail of 3 dropped
    few = perplexity(model, stream, seq_len=10, max_windows=3)
    assert few.windows == 3
    assert few.nll == pytest.approx(reference_nll(model, stream[0][:30], 10), rel=1e-6)


def test_batch_size_and_loss_chunk_do_not_change_the_answer(stream):
    model = Bigram()
    base = perplexity(model, stream, seq_len=10)
    for kwargs in ({"batch_size": 4}, {"batch_size": 10}, {"loss_chunk": 3}, {"loss_chunk": 1}):
        assert perplexity(model, stream, seq_len=10, **kwargs).nll == pytest.approx(base.nll, rel=1e-6)  # float32 summation order


def test_a_one_dimensional_stream_and_a_bare_logits_tensor_are_accepted(stream):
    class Bare(Bigram):
        def forward(self, input_ids, **_):
            return self.table[input_ids]

    model = Bare()
    assert perplexity(model, stream[0], seq_len=10).nll == pytest.approx(
        reference_nll(model, stream[0], 10), rel=1e-6)


def test_perplexity_runs_in_float32_even_for_a_half_precision_model(stream):
    model = Bigram().to(torch.bfloat16)
    result = perplexity(model, stream, seq_len=10)
    assert math.isfinite(result.perplexity)
    assert result.nll == pytest.approx(reference_nll(model.float(), stream[0], 10), rel=0.05)


def test_the_models_mode_is_restored_and_no_gradients_are_kept(stream):
    model = Bigram().train()
    perplexity(model, stream, seq_len=10)
    assert model.training
    assert all(p.grad is None for p in model.parameters())
    perplexity(model.eval(), stream, seq_len=10)
    assert not model.training


def test_input_validation(stream):
    with pytest.raises(ValueError, match="not even one window"):
        perplexity(Bigram(), stream[:, :5], seq_len=10)
    with pytest.raises(ValueError, match="seq_len"):
        perplexity(Bigram(), stream, seq_len=1)
    with pytest.raises(ValueError, match="one stream"):
        perplexity(Bigram(), torch.zeros(2, 20, dtype=torch.long), seq_len=10)


def test_a_uniform_model_has_perplexity_equal_to_the_vocabulary_size(stream):
    class Uniform(nn.Module):
        def forward(self, input_ids, **_):
            return torch.zeros(*input_ids.shape, 11)

    assert perplexity(Uniform(), stream, seq_len=10).perplexity == pytest.approx(11.0, rel=1e-6)


def test_calibration_batches_are_reproducible_windows_of_the_stream(stream):
    a = calibration_batches(stream, seq_len=16, n_windows=6, seed=1, batch_size=4)
    b = calibration_batches(stream, seq_len=16, n_windows=6, seed=1, batch_size=4)
    c = calibration_batches(stream, seq_len=16, n_windows=6, seed=2, batch_size=4)
    assert [x["input_ids"].shape for x in a] == [(4, 16), (2, 16)]
    assert all(torch.equal(x["input_ids"], y["input_ids"]) for x, y in zip(a, b))
    assert not all(torch.equal(x["input_ids"], y["input_ids"]) for x, y in zip(a, c))
    flat = stream[0]
    for row in a[0]["input_ids"]:
        assert any(torch.equal(row, flat[s:s + 16]) for s in range(len(flat) - 15))
    assert torch.equal(a[0]["labels"], a[0]["input_ids"])
    with pytest.raises(ValueError, match="fewer than"):
        calibration_batches(stream, seq_len=500, n_windows=1)


def test_tokenize_corpus_returns_one_stream():
    class Tok:
        def __call__(self, text, return_tensors):
            return types.SimpleNamespace(input_ids=torch.tensor([[len(w) for w in text.split()]]))

    assert tokenize_corpus(Tok(), "a bb ccc").tolist() == [[1, 2, 3]]

    class Batched:
        def __call__(self, text, return_tensors):
            return types.SimpleNamespace(input_ids=torch.zeros(2, 3, dtype=torch.long))

    with pytest.raises(ValueError, match="one stream"):
        tokenize_corpus(Batched(), "x")


def test_load_text_explains_a_missing_datasets_package(monkeypatch):
    monkeypatch.setitem(sys.modules, "datasets", None)
    with pytest.raises(ImportError, match="datasets"):
        load_text()


def test_load_text_joins_rows_with_a_blank_line(monkeypatch):
    fake = types.ModuleType("datasets")
    fake.load_dataset = lambda name, config, split: {"text": ["one", "two"]}
    monkeypatch.setitem(sys.modules, "datasets", fake)
    assert load_text() == "one\n\ntwo"


def test_zero_shot_wrapper_passes_the_model_through_and_keeps_numeric_metrics(monkeypatch):
    seen = {}
    lm_eval = types.ModuleType("lm_eval")
    models = types.ModuleType("lm_eval.models")
    hf = types.ModuleType("lm_eval.models.huggingface")

    class HFLM:
        def __init__(self, pretrained, tokenizer, batch_size):
            seen["model"], seen["tokenizer"], seen["batch"] = pretrained, tokenizer, batch_size

    def simple_evaluate(model, tasks, num_fewshot, limit):
        seen.update(tasks=tasks, fewshot=num_fewshot, limit=limit, wrapped=model)
        return {"results": {"piqa": {"acc,none": 0.7, "alias": "piqa", "acc_stderr,none": 0.01}}}

    hf.HFLM, lm_eval.simple_evaluate = HFLM, simple_evaluate
    for name, module in (("lm_eval", lm_eval), ("lm_eval.models", models),
                         ("lm_eval.models.huggingface", hf)):
        monkeypatch.setitem(sys.modules, name, module)

    model, tokenizer = Bigram(), object()
    out = zero_shot_eval(model, tokenizer, tasks=("piqa",), batch_size=4, limit=10)
    assert out == {"piqa": {"acc,none": 0.7, "acc_stderr,none": 0.01}}
    assert seen["model"] is model and seen["tokenizer"] is tokenizer and seen["batch"] == 4
    assert seen["tasks"] == ["piqa"] and seen["fewshot"] == 0 and seen["limit"] == 10


def test_zero_shot_explains_a_missing_harness(monkeypatch):
    monkeypatch.setitem(sys.modules, "lm_eval", None)
    with pytest.raises(ImportError, match="lm-eval"):
        zero_shot_eval(Bigram(), object())
