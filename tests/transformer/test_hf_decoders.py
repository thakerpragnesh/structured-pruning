"""The same surgery on real HuggingFace decoders (random weights, built from
a config -- no download), under both attention implementations.

The stub tests prove the arithmetic; these prove the bookkeeping HuggingFace
itself depends on (`num_key_value_groups`, `head_dim`, shape-inferred head
counts, rotary embeddings, the real SwiGLU `act_fn`) survives a cut, by
comparing against zero-ablation of the original model.
"""
import pytest
import torch

transformers = pytest.importorskip("transformers")

from prunelib.transformer import (  # noqa: E402
    FFNCalibrator, GQAHeadSelector, HeadCalibrator, LlamaLayerAdapter, NeuronSelector,
    OVNormHeadSelector, Qwen3LayerAdapter, Selection, prune_attention_heads, prune_ffn_layer,
    prune_model_attention, resolve_adapter,
)

HIDDEN, HEADS, KV_HEADS, HEAD_DIM, INTERMEDIATE, LAYERS = 32, 8, 2, 8, 64, 2


def build(family, impl):
    common = dict(
        vocab_size=100, hidden_size=HIDDEN, intermediate_size=INTERMEDIATE,
        num_hidden_layers=LAYERS, num_attention_heads=HEADS, num_key_value_heads=KV_HEADS,
        max_position_embeddings=64, use_cache=False,
        # head_dim 8 with 8 heads gives 64 query features against hidden 32: a non-square o_proj.
        head_dim=HEAD_DIM,
    )
    if family == "llama":
        config = transformers.LlamaConfig(**common)
        cls = transformers.LlamaForCausalLM
    else:
        if not hasattr(transformers, "Qwen3Config"):
            pytest.skip("this transformers has no Qwen3")
        config = transformers.Qwen3Config(**common)
        cls = transformers.Qwen3ForCausalLM
    config._attn_implementation = impl
    torch.manual_seed(0)
    return cls(config).eval()


def logits(model):
    with torch.no_grad():
        return model(input_ids=torch.tensor([[1, 5, 9, 13, 17, 21], [2, 6, 10, 14, 18, 22]])).logits


def silence_heads(model, layer_idx, heads):
    cols = torch.cat([torch.arange(h * HEAD_DIM, (h + 1) * HEAD_DIM) for h in heads])

    def hook(_module, args):
        x = args[0].clone()
        x[..., cols] = 0
        return (x,)

    return model.model.layers[layer_idx].self_attn.o_proj.register_forward_pre_hook(hook)


def silence_neurons(model, layer_idx, neurons):
    def hook(_module, args):
        x = args[0].clone()
        x[..., list(neurons)] = 0
        return (x,)

    return model.model.layers[layer_idx].mlp.down_proj.register_forward_pre_hook(hook)


class Fixed(NeuronSelector):
    def __init__(self, keep):
        self.keep = keep

    def select(self, ctx):
        return Selection.of(self.keep, num_neurons=ctx.num_neurons)


CASES = [(family, impl) for family in ("llama", "qwen3") for impl in ("eager", "sdpa")]


@pytest.mark.parametrize("family,impl", CASES)
def test_dropping_heads_from_each_group_matches_zero_ablation(family, impl):
    model = build(family, impl)
    drop = [0, 3, 4, 7]  # group size 4: two from each group
    handle = silence_heads(model, 1, drop)
    expected = logits(model)
    handle.remove()

    prune_attention_heads(model, 1, drop)

    attn = model.model.layers[1].self_attn
    assert attn.q_proj.out_features == 4 * HEAD_DIM and attn.num_key_value_groups == 2
    assert torch.allclose(logits(model), expected, atol=1e-5)


@pytest.mark.parametrize("family,impl", CASES)
def test_dropping_a_whole_group_matches_zero_ablation(family, impl):
    model = build(family, impl)
    handle = silence_heads(model, 0, [4, 5, 6, 7])
    expected = logits(model)
    handle.remove()

    prune_attention_heads(model, 0, [4, 5, 6, 7])

    attn = model.model.layers[0].self_attn
    assert attn.k_proj.out_features == 1 * HEAD_DIM and attn.num_key_value_groups == 4
    assert torch.allclose(logits(model), expected, atol=1e-5)


@pytest.mark.parametrize("family,impl", CASES)
def test_pruning_ffn_neurons_matches_zero_ablation(family, impl):
    model = build(family, impl)
    keep = list(range(0, INTERMEDIATE, 3))
    dropped = [i for i in range(INTERMEDIATE) if i not in keep]
    handle = silence_neurons(model, 0, dropped)
    expected = logits(model)
    handle.remove()

    prune_ffn_layer(model, 0, Fixed(keep))

    mlp = model.model.layers[0].mlp
    assert mlp.gate_proj.out_features == mlp.up_proj.out_features == len(keep)
    assert mlp.intermediate_size == len(keep)
    assert torch.allclose(logits(model), expected, atol=1e-5)


@pytest.mark.parametrize("family,impl", CASES)
def test_the_whole_selector_pipeline_runs_and_the_model_still_generates(family, impl):
    model = build(family, impl)
    prune_model_attention(model, GQAHeadSelector(OVNormHeadSelector(50)))
    prune_model_attention(model, GQAHeadSelector(OVNormHeadSelector(50), granularity="group"),
                          layer_indices=[0])
    out = logits(model)
    assert out.shape == (2, 6, 100) and torch.isfinite(out).all()
    # Autoregressive decoding with a KV cache (per-layer key/value head counts now differ).
    with torch.no_grad():
        generated = model.generate(torch.tensor([[1, 5, 9]]), max_new_tokens=4, do_sample=False,
                                   use_cache=True, pad_token_id=0)
    assert generated.shape == (1, 7)


@pytest.mark.parametrize("family", ["llama", "qwen3"])
def test_calibration_works_on_the_real_model(family):
    model = build(family, "eager")
    batches = [{"input_ids": torch.tensor([[1, 5, 9, 13, 17, 21]])}]
    ffn = FFNCalibrator(model).collect(batches, 0)
    heads = HeadCalibrator(model).collect(batches, 0)
    assert ffn.num_neurons == INTERMEDIATE
    assert heads.num_heads == HEADS and heads.head_dim == HEAD_DIM


@pytest.mark.parametrize("family,adapter_type", [("llama", LlamaLayerAdapter),
                                                 ("qwen3", Qwen3LayerAdapter)])
def test_the_right_adapter_is_resolved_for_the_task_model(family, adapter_type):
    adapter = resolve_adapter(build(family, "eager"))
    assert type(adapter) is adapter_type
    assert (adapter.num_attention_heads(0), adapter.num_key_value_heads(0)) == (HEADS, KV_HEADS)
    assert adapter.num_layers() == LAYERS
