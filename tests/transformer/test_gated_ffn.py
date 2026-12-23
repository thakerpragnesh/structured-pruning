"""Pruning a SwiGLU block: `down(silu(gate(x)) * up(x))`.

Neuron `i` is row `i` of `gate` and of `up` and column `i` of `down`. The
oracle is zero-ablation of the hidden state at the input of `down_proj`.
"""
import pytest
import torch

from prunelib.transformer import (
    ActivationAwareSelector, FFNCalibrator, FFNContext, FFNSurgeon, InOutNormSelector,
    NeuronSelector, Selection, TwinRedundancySelector, prune_ffn_layer, prune_model_ffn,
    resolve_adapter,
)
from conftest import StubDecoder


def ids():
    return torch.tensor([[3, 4, 5, 6, 7], [8, 9, 10, 11, 12]])


def zero_ablated_output(model, layer_idx, dropped):
    down = model.layers[layer_idx].mlp.down_proj

    def hook(_module, args):
        x = args[0].clone()
        x[..., list(dropped)] = 0
        return (x,)

    handle = down.register_forward_pre_hook(hook)
    try:
        with torch.no_grad():
            return model(ids())
    finally:
        handle.remove()


class Fixed(NeuronSelector):
    """Keeps exactly the given neurons, optionally merging the rest."""

    def __init__(self, keep, merge_map=None):
        self.keep, self.merge_map = keep, merge_map

    def select(self, ctx):
        return Selection.of(self.keep, self.merge_map, num_neurons=ctx.num_neurons)


def test_pruning_a_gated_ffn_equals_zero_ablating_the_dropped_neurons(decoder):
    keep = [0, 2, 3, 7, 8, 11, 12, 20]
    dropped = [i for i in range(24) if i not in keep]
    expected = zero_ablated_output(decoder, 1, dropped)

    kept = prune_ffn_layer(decoder, 1, Fixed(keep))

    mlp = decoder.layers[1].mlp
    assert kept == 8
    assert mlp.gate_proj.out_features == mlp.up_proj.out_features == 8
    assert mlp.down_proj.in_features == 8
    with torch.no_grad():
        assert torch.allclose(decoder(ids()), expected, atol=1e-6)


def test_gate_and_up_are_sliced_by_the_same_rows(decoder):
    mlp = decoder.layers[0].mlp
    gate, up, down = (m.weight.data.clone() for m in (mlp.gate_proj, mlp.up_proj, mlp.down_proj))
    keep = [1, 5, 9]

    prune_ffn_layer(decoder, 0, Fixed(keep))

    assert torch.equal(mlp.gate_proj.weight, gate[keep])
    assert torch.equal(mlp.up_proj.weight, up[keep])
    assert torch.equal(mlp.down_proj.weight, down[:, keep])


def test_merge_folds_the_dropped_neurons_down_column_into_the_survivor():
    torch.manual_seed(0)
    model = StubDecoder()
    down = model.layers[0].mlp.down_proj.weight.data.clone()

    prune_ffn_layer(model, 0, Fixed([0, 1], merge_map={5: (1, 0.5)}))

    new_down = model.layers[0].mlp.down_proj.weight.data
    assert torch.allclose(new_down[:, 1], down[:, 1] + 0.5 * down[:, 5])
    assert torch.equal(new_down[:, 0], down[:, 0])


def test_surgeon_requires_gate_and_up_to_match():
    model = StubDecoder()
    mlp = model.layers[0].mlp
    bad_up = torch.nn.Linear(16, 20, bias=False)
    with pytest.raises(ValueError, match="same shape"):
        FFNSurgeon().resize_gated(mlp.gate_proj, bad_up, mlp.down_proj, [0, 1])


def test_context_concatenates_gate_and_up_as_the_neurons_input_weights(decoder):
    gate, up, down = (decoder.layers[0].mlp.gate_proj, decoder.layers[0].mlp.up_proj,
                      decoder.layers[0].mlp.down_proj)
    ctx = FFNContext.from_gated_layers(gate, up, down)
    assert ctx.gated and ctx.num_neurons == 24
    assert ctx.intermediate_weight.shape == (24, 32)
    assert torch.equal(ctx.intermediate_weight[:, :16], gate.weight)
    assert torch.equal(ctx.intermediate_weight[:, 16:], up.weight)
    assert torch.equal(ctx.output_weight, down.weight)


def test_in_out_norm_selector_scores_a_neuron_by_both_input_matrices(decoder):
    ctx = FFNContext.from_gated_layers(*(getattr(decoder.layers[0].mlp, n)
                                         for n in ("gate_proj", "up_proj", "down_proj")))
    mlp = decoder.layers[0].mlp
    in_norm = torch.sqrt(mlp.gate_proj.weight.square().sum(1) + mlp.up_proj.weight.square().sum(1))
    out_norm = mlp.down_proj.weight.norm(dim=0)
    assert torch.allclose(InOutNormSelector(50).importance(ctx), in_norm * out_norm, atol=1e-6)


def test_calibrator_measures_the_hidden_state_at_down_proj_input(decoder):
    batches = [{"input_ids": ids()}]
    stats = FFNCalibrator(decoder).collect(batches, 1)

    mlp = decoder.layers[1].mlp
    captured = []
    handle = mlp.down_proj.register_forward_pre_hook(lambda _m, a: captured.append(a[0].detach()))
    with torch.no_grad():
        decoder(**batches[0])
    handle.remove()
    hidden = captured[0].reshape(-1, 24)
    assert stats.num_neurons == 24 and stats.tokens == 10
    assert torch.allclose(stats.mean, hidden.mean(0), atol=1e-5)
    assert torch.allclose(stats.mean_abs, hidden.abs().mean(0), atol=1e-5)


def test_calibrator_drops_padding_for_a_gated_ffn(decoder):
    batch = {"input_ids": torch.tensor([[3, 4, 0, 0]]), "attention_mask": torch.tensor([[1, 1, 0, 0]])}
    assert FFNCalibrator(decoder).collect([batch], 0).tokens == 2


def test_activation_aware_selection_runs_on_a_gated_layer(decoder):
    stats = FFNCalibrator(decoder).collect([{"input_ids": ids()}], 0)
    kept = prune_ffn_layer(decoder, 0, ActivationAwareSelector(50), stats=stats)
    assert kept == 12
    assert decoder.layers[0].mlp.down_proj.in_features == 12


def test_bias_compensation_preserves_the_mean_output_of_a_gated_block():
    def mean_mlp_output(model):
        captured = []
        handle = model.layers[0].mlp.register_forward_hook(
            lambda _m, _i, out: captured.append(out.detach().mean(dim=(0, 1))))
        with torch.no_grad():
            model(ids())
        handle.remove()
        return captured[0]

    keep = list(range(0, 24, 2))
    results = {}
    for compensate in (False, True):
        torch.manual_seed(0)
        model = StubDecoder(down_bias=True)
        before = mean_mlp_output(model)
        stats = FFNCalibrator(model).collect([{"input_ids": ids()}], 0)
        prune_ffn_layer(model, 0, Fixed(keep), stats=stats, compensate_bias=compensate)
        results[compensate] = (before, mean_mlp_output(model))

    assert torch.allclose(*results[True], atol=1e-5)
    assert not torch.allclose(*results[False], atol=1e-3)


def test_compensation_without_a_down_bias_explains_itself(decoder):
    stats = FFNCalibrator(decoder).collect([{"input_ids": ids()}], 0)
    with pytest.raises(ValueError, match="no bias"):
        prune_ffn_layer(decoder, 0, Fixed([0, 1, 2]), stats=stats, compensate_bias=True)


def test_prune_model_ffn_uniform_and_global_cut_every_layer(decoder):
    kept = prune_model_ffn(decoder, InOutNormSelector(50))
    assert kept == {0: 12, 1: 12, 2: 12}

    other = StubDecoder()
    kept = prune_model_ffn(other, InOutNormSelector(50), allocation="global")
    assert sum(kept.values()) == 36
    for idx, n in kept.items():
        assert other.layers[idx].mlp.gate_proj.out_features == n
        assert other.layers[idx].mlp.down_proj.in_features == n


def test_a_pruned_gated_model_still_runs(decoder):
    prune_model_ffn(decoder, InOutNormSelector(60))
    with torch.no_grad():
        assert decoder(ids()).shape == (2, 5, 16)


def test_the_plain_pair_accessors_refuse_a_gated_adapter(decoder):
    adapter = resolve_adapter(decoder)
    assert adapter.is_gated
    with pytest.raises(TypeError, match="get_gated_ffn"):
        adapter.get_ffn(0)
    with pytest.raises(TypeError, match="set_gated_ffn"):
        adapter.set_ffn(0, None, None)


def test_twin_selector_still_merges_on_a_gated_layer(decoder):
    # Twin pairs are index pairs; surgery folds the dropped neuron into its twin.
    prune_ffn_layer(decoder, 0, TwinRedundancySelector([(2, 9)], merge=True))
    assert decoder.layers[0].mlp.gate_proj.out_features == 23
