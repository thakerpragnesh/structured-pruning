"""Adapter resolution and the model-level bookkeeping for Llama/Qwen-style
decoders, against the stub (and, in `test_hf_decoders.py`, real
HuggingFace classes)."""
import pytest
import torch

from conftest import StubCausalLM, StubDecoder
from prunelib.transformer import (
    BertLayerAdapter, DecoderLayerAdapter, GQAHeadSelector, InOutNormSelector, LlamaLayerAdapter,
    OVNormHeadSelector, Qwen3LayerAdapter, prune_model_attention, prune_model_ffn,
    resolve_adapter,
)


def ids():
    return torch.tensor([[3, 4, 5, 6, 7]])


def test_a_llama_shaped_model_resolves_to_the_llama_adapter(decoder):
    adapter = resolve_adapter(decoder)
    assert type(adapter) is LlamaLayerAdapter
    assert isinstance(adapter, DecoderLayerAdapter)


def test_a_model_with_qk_norm_resolves_to_the_qwen3_adapter():
    assert type(resolve_adapter(StubDecoder(qk_norm=True))) is Qwen3LayerAdapter


def test_a_task_model_resolves_through_its_base_model(causal_lm):
    adapter = resolve_adapter(causal_lm)
    assert adapter.model is causal_lm.model
    assert adapter.num_layers() == 3


def test_bert_still_resolves_to_the_bert_adapter(model):
    assert type(resolve_adapter(model)) is BertLayerAdapter


def test_head_counts_come_from_the_projection_shapes(decoder):
    adapter = resolve_adapter(decoder)
    assert adapter.num_attention_heads(0) == 8
    assert adapter.num_key_value_heads(0) == 2


def test_multi_head_adapters_report_one_kv_head_per_query_head(model):
    adapter = resolve_adapter(model)
    assert adapter.num_key_value_heads(0) == adapter.num_attention_heads(0) == 2


def test_set_attention_heads_rewrites_the_group_size(decoder):
    prune_model_attention(decoder, GQAHeadSelector(OVNormHeadSelector(50)), layer_indices=[0])
    adapter = resolve_adapter(decoder)
    assert (adapter.num_attention_heads(0), adapter.num_key_value_heads(0)) == (4, 2)
    assert decoder.layers[0].self_attn.num_key_value_groups == 2
    assert decoder.layers[1].self_attn.num_key_value_groups == 4  # other layers untouched


def test_adapter_rejects_a_quartet_whose_head_dim_changed(decoder):
    adapter = resolve_adapter(decoder)
    q, k, v, o = adapter.get_attention_heads(0)
    bad_q = torch.nn.Linear(16, 30, bias=False)  # not a multiple of head_dim 4 heads
    with pytest.raises(ValueError, match="head_dim cannot change"):
        adapter.set_attention_heads(0, bad_q, k, v, o, num_heads=8)


def test_adapter_rejects_key_value_projections_of_the_wrong_size(decoder):
    adapter = resolve_adapter(decoder)
    q, k, v, o = adapter.get_attention_heads(0)
    with pytest.raises(ValueError, match="key/value projections"):
        adapter.set_attention_heads(0, q, k, v, o, num_heads=8, num_kv_heads=3)


def test_adapter_rejects_a_key_value_count_that_does_not_divide_the_heads(decoder):
    adapter = resolve_adapter(decoder)
    q, _, _, o = adapter.get_attention_heads(0)
    k3 = torch.nn.Linear(16, 3 * 4, bias=False)
    v3 = torch.nn.Linear(16, 3 * 4, bias=False)
    with pytest.raises(ValueError, match="evenly"):
        adapter.set_attention_heads(0, q, k3, v3, o, num_heads=8, num_kv_heads=3)


def test_qwen3_adapter_refuses_a_norm_that_is_not_per_head_dim():
    model = StubDecoder(qk_norm=True)
    model.layers[0].self_attn.q_norm = torch.nn.LayerNorm(7)
    adapter = resolve_adapter(model)
    q, k, v, o = adapter.get_attention_heads(0)
    with pytest.raises(ValueError, match="q_norm"):
        adapter.set_attention_heads(0, q, k, v, o, num_heads=8, num_kv_heads=2)


def test_qwen3_stub_prunes_and_runs_with_qk_norm_untouched():
    model = StubDecoder(qk_norm=True)
    norm_before = model.layers[0].self_attn.q_norm.weight.data.clone()
    prune_model_attention(model, GQAHeadSelector(OVNormHeadSelector(50)))
    assert torch.equal(model.layers[0].self_attn.q_norm.weight.data, norm_before)
    with torch.no_grad():
        assert model(ids()).shape == (1, 5, 16)


def test_the_whole_pipeline_runs_through_a_task_model(causal_lm):
    prune_model_attention(causal_lm, GQAHeadSelector(OVNormHeadSelector(50)))
    prune_model_ffn(causal_lm, InOutNormSelector(50))
    with torch.no_grad():
        assert causal_lm(ids()).shape == (1, 5, 16)
    assert causal_lm.model.layers[2].mlp.gate_proj.out_features == 12


def test_multi_head_layers_are_installed_without_a_num_kv_heads_argument(model):
    """`num_kv_heads` is only passed for grouped layers, so an adapter written
    against the original `set_attention_heads` signature keeps working."""
    from prunelib.transformer import prune_attention_heads

    calls = []

    class Recording(BertLayerAdapter):
        def set_attention_heads(self, layer_idx, query, key, value, output, num_heads):
            calls.append(num_heads)
            super().set_attention_heads(layer_idx, query, key, value, output, num_heads)

    assert prune_attention_heads(model, 0, [1], adapter=Recording(model)) == 1
    assert calls == [1]
