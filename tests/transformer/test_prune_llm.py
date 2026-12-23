"""`prune_llm`, the heads-then-FFN recipe, and the 09 experiment script."""
import importlib.util
import sys
from pathlib import Path

import pytest
import torch

from conftest import StubDecoder
from prunelib.transformer import (
    FFN_BASELINES, HEAD_BASELINES, calibration_batches, perplexity, prune_llm,
)

ROOT = Path(__file__).resolve().parents[2]


def ids():
    return torch.tensor([[3, 4, 5, 6, 7], [8, 9, 10, 11, 12]])


def batches():
    return [{"input_ids": ids(), "labels": ids().clone()}]


class LMHead(torch.nn.Module):
    """Gives the stub decoder logits and a loss, so gradient importance runs."""

    def __init__(self):
        super().__init__()
        self.model = StubDecoder()
        self.lm_head = torch.nn.Linear(16, 40)

    @property
    def base_model(self):
        return self.model

    @property
    def device(self):
        return self.model.device

    def forward(self, input_ids, attention_mask=None, labels=None):
        logits = self.lm_head(self.model(input_ids))
        out = type("Out", (), {})()
        out.logits = logits
        out.loss = None
        if labels is not None:
            out.loss = torch.nn.functional.cross_entropy(
                logits[:, :-1].reshape(-1, 40), labels[:, 1:].reshape(-1))
        return out


def test_the_recipe_cuts_heads_then_ffn_and_reports_what_is_left():
    model = LMHead()
    report = prune_llm(model, batches(), head_percent=50, ffn_percent=50)
    assert report["heads"] == {0: 4, 1: 4, 2: 4}
    assert report["kv_heads"] == {0: 2, 1: 2, 2: 2}
    assert report["ffn"] == {0: 12, 1: 12, 2: 12}
    with torch.no_grad():
        assert model(ids()).logits.shape == (2, 5, 40)


def test_a_zero_percent_part_is_skipped_entirely():
    model = LMHead()
    before = [tuple(p.shape) for p in model.parameters()]
    report = prune_llm(model, batches(), head_percent=0, ffn_percent=0)
    assert report == {"heads": {}, "kv_heads": {}, "ffn": {}}
    assert before == [tuple(p.shape) for p in model.parameters()]


@pytest.mark.parametrize("head", sorted(HEAD_BASELINES))
def test_every_head_criterion_runs_through_the_recipe(head):
    model = LMHead()
    report = prune_llm(model, batches(), head_method=head, head_percent=50)
    assert set(report["heads"].values()) == {4}


@pytest.mark.parametrize("ffn", sorted(FFN_BASELINES))
def test_every_ffn_criterion_runs_through_the_recipe(ffn):
    model = LMHead()
    report = prune_llm(model, batches(), ffn_method=ffn, ffn_percent=50)
    assert set(report["ffn"].values()) == {12}


def test_group_granularity_shrinks_key_value_heads():
    report = prune_llm(LMHead(), batches(), head_percent=50, granularity="group")
    assert set(report["kv_heads"].values()) == {1} and set(report["heads"].values()) == {4}


def test_ffn_width_can_be_aligned():
    report = prune_llm(LMHead(), batches(), ffn_percent=50, round_to_multiple=8)
    assert set(report["ffn"].values()) == {16}  # 12 -> nearest multiple of 8


def test_the_same_seed_reproduces_a_random_cut_and_another_seed_changes_it():
    def cut(seed):
        torch.manual_seed(0)
        model = LMHead()
        prune_llm(model, batches(), head_method="random", head_percent=50,
                  ffn_method="random", ffn_percent=50, seed=seed)
        return model.model.layers[0].mlp.gate_proj.weight.clone(), \
            model.model.layers[0].self_attn.q_proj.weight.clone()

    a, b, c = cut(1), cut(1), cut(2)
    assert all(torch.equal(x, y) for x, y in zip(a, b))
    assert not all(torch.equal(x, y) for x, y in zip(a, c))


def test_unknown_method_names_are_rejected_before_anything_is_cut():
    model = LMHead()
    before = [p.clone() for p in model.parameters()]
    with pytest.raises(ValueError, match="unknown head method"):
        prune_llm(model, batches(), head_method="wanda", head_percent=50)
    with pytest.raises(ValueError, match="unknown ffn method"):
        prune_llm(model, batches(), ffn_method="wanda", ffn_percent=50)
    assert all(torch.equal(a, b) for a, b in zip(before, model.parameters()))


def test_compensation_on_a_bias_free_model_says_why_it_cannot():
    with pytest.raises(ValueError, match="no bias"):
        prune_llm(LMHead(), batches(), head_percent=50, compensate_bias=True)


def test_the_recipe_runs_on_a_real_hf_decoder_and_perplexity_stays_finite():
    transformers = pytest.importorskip("transformers")
    config = transformers.LlamaConfig(
        vocab_size=100, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=8, num_key_value_heads=2, head_dim=8, use_cache=False,
        max_position_embeddings=64)
    torch.manual_seed(0)
    model = transformers.LlamaForCausalLM(config).eval()
    stream = torch.randint(0, 100, (1, 400))
    dense = perplexity(model, stream, seq_len=32)
    prune_llm(model, calibration_batches(stream, 32, 4), head_method="activation", head_percent=50,
              ffn_method="fluctuation", ffn_percent=50)
    pruned = perplexity(model, stream, seq_len=32)
    assert torch.isfinite(torch.tensor(pruned.perplexity)) and pruned.windows == dense.windows


def _load_script():
    spec = importlib.util.spec_from_file_location("exp09", ROOT / "experiments" / "09_llm_prune.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["exp09"] = module
    spec.loader.exec_module(module)
    return module


def test_the_experiment_script_runs_in_smoke_mode_and_writes_a_row(tmp_path):
    pytest.importorskip("transformers")
    script = _load_script()
    out = tmp_path / "rows" / "llm.csv"
    args = script.parser().parse_args(
        ["--smoke", "--head-method", "activation", "--ffn-method", "fluctuation",
         "--out", str(out), "--latency"])
    args.seq_len, args.calib_seq_len, args.calib_windows = 32, 32, 4
    args.head_percent = args.ffn_percent = 50
    args.generate = "x"
    row = script.run(args)

    assert row["params_pruned"] < row["params_dense"]
    assert row["block_params_pruned"] < row["block_params_dense"]
    assert row["pruned_ppl"] > 0 and row["windows"] == 4
    assert row["head_percent_realized"] == 50.0 and row["ffn_percent_realized"] == 50.0
    lines = out.read_text().strip().splitlines()
    assert lines[0].split(",") == script.FIELDS and len(lines) == 2
    script.run(args)  # a second run appends, without repeating the header
    assert len(out.read_text().strip().splitlines()) == 3
