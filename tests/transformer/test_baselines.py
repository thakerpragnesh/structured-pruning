"""The comparison baselines: random, magnitude, fluctuation (FLAP)."""
import pytest
import torch

from conftest import StubDecoder
from prunelib.transformer import (
    CalibrationStats, FFN_BASELINES, FFNCalibrator, FFNContext, FluctuationNeuronSelector,
    GQAHeadSelector, HEAD_BASELINES, HeadCalibrator, HeadContext, MagnitudeHeadSelector,
    RandomHeadSelector, RandomNeuronSelector, needs_calibration, prune_model_attention,
    prune_model_ffn,
)


def ids():
    return torch.tensor([[3, 4, 5, 6, 7], [8, 9, 10, 11, 12]])


def ffn_ctx(model, layer=0, stats=None, layer_index=None):
    m = model.layers[layer].mlp
    return FFNContext.from_gated_layers(m.gate_proj, m.up_proj, m.down_proj, stats=stats,
                                        layer_index=layer_index)


def head_ctx(model, layer=0, layer_index=None):
    a = model.layers[layer].self_attn
    return HeadContext.from_layers(a.q_proj, a.k_proj, a.v_proj, a.o_proj, 8, num_kv_heads=2,
                                   layer_index=layer_index)


def test_random_selection_is_reproducible_and_depends_on_seed_and_layer(decoder):
    pick = lambda seed, layer: RandomNeuronSelector(50, seed=seed).select(
        ffn_ctx(decoder, layer_index=layer)).keep_indices
    assert pick(0, 1) == pick(0, 1)
    assert pick(0, 1) != pick(1, 1)
    assert pick(0, 1) != pick(0, 2)
    assert len(pick(0, 1)) == 12


def test_random_selection_is_not_a_fixed_prefix(decoder):
    kept = RandomNeuronSelector(50, seed=0).select(ffn_ctx(decoder)).keep_indices
    assert kept != list(range(12)) and kept != list(range(12, 24))


def test_random_heads_work_under_the_gqa_wrapper(decoder):
    selector = GQAHeadSelector(RandomHeadSelector(50, seed=4))
    keep = selector.select(head_ctx(decoder))
    assert len({h // 4 for h in keep}) == 2 and len(keep) == 4
    per_group = [sum(1 for h in keep if h // 4 == g) for g in range(2)]
    assert per_group[0] == per_group[1]


def test_magnitude_head_score_is_the_norm_of_the_heads_own_parameters(decoder):
    ctx = head_ctx(decoder)
    scores = MagnitudeHeadSelector(50, p=2).importance(ctx)
    attn = decoder.layers[0].self_attn
    for h in range(8):
        q = attn.q_proj.weight[h * 4:(h + 1) * 4]
        o = attn.o_proj.weight[:, h * 4:(h + 1) * 4]
        expected = torch.sqrt(q.square().sum() + o.square().sum())
        assert torch.allclose(scores[h], expected, atol=1e-5)


def test_magnitude_head_selector_prefers_the_larger_head(decoder):
    attn = decoder.layers[0].self_attn
    attn.q_proj.weight.data[8:12] *= 100  # make head 2 enormous
    attn.o_proj.weight.data[:, 8:12] *= 100
    assert 2 in MagnitudeHeadSelector(87.5).select(head_ctx(decoder))


def test_fluctuation_score_is_variance_times_squared_output_column_norm(decoder):
    stats = FFNCalibrator(decoder).collect([{"input_ids": ids()}], 0)
    ctx = ffn_ctx(decoder, stats=stats)
    scores = FluctuationNeuronSelector(50).importance(ctx)
    col_sq = decoder.layers[0].mlp.down_proj.weight.square().sum(dim=0)
    variance = stats.rms.square() - stats.mean.square()
    assert torch.allclose(scores, variance.clamp_min(0) * col_sq, rtol=1e-4, atol=1e-8)


def test_a_constant_neuron_is_pruned_first_however_large_its_weights():
    # neuron 0 never varies (variance 0) but has the biggest output column; neuron 1 varies.
    stats = CalibrationStats(mean=torch.tensor([5.0, 0.0, 0.0, 0.0]),
                             mean_abs=torch.tensor([5.0, 1.0, 1.0, 1.0]),
                             rms=torch.tensor([5.0, 1.0, 1.0, 1.0]), tokens=10)
    ctx = FFNContext(intermediate_weight=torch.ones(4, 3),
                     output_weight=torch.tensor([[9.0, 1, 1, 1]] * 2), stats=stats)
    assert 0 not in FluctuationNeuronSelector(25).select(ctx).keep_indices


def test_fluctuation_requires_calibration(decoder):
    with pytest.raises(ValueError, match="calibration statistics"):
        FluctuationNeuronSelector(50).select(ffn_ctx(decoder))


def test_negative_variance_from_rounding_is_clamped():
    stats = CalibrationStats(mean=torch.tensor([1.0]), mean_abs=torch.tensor([1.0]),
                             rms=torch.tensor([0.999999]), tokens=3)
    ctx = FFNContext(intermediate_weight=torch.ones(1, 2), output_weight=torch.ones(2, 1),
                     stats=stats)
    assert FluctuationNeuronSelector(0).importance(ctx).item() == 0.0


def test_calibration_requirements_are_reported():
    assert needs_calibration("ffn", "random") is None
    assert needs_calibration("ffn", "fluctuation") == "stats"
    assert needs_calibration("head", "activation_std") == "stats"
    assert needs_calibration("head", "gradient") == "gradient"
    with pytest.raises(ValueError, match="unknown ffn baseline"):
        needs_calibration("ffn", "wanda")
    with pytest.raises(ValueError, match="unknown"):
        needs_calibration("kv", "random")


@pytest.mark.parametrize("name", sorted(FFN_BASELINES))
def test_every_ffn_baseline_prunes_a_gated_model_to_the_same_budget(name):
    model = StubDecoder()
    stats = (FFNCalibrator(model).collect_many([{"input_ids": ids()}])
             if needs_calibration("ffn", name) else None)
    selector = FFN_BASELINES[name](50)
    kept = prune_model_ffn(model, selector, stats_by_layer=stats)
    assert set(kept.values()) == {12}
    with torch.no_grad():
        assert model(ids()).shape == (2, 5, 16)


@pytest.mark.parametrize("name", [n for n in sorted(HEAD_BASELINES) if n != "gradient"])
def test_every_head_baseline_prunes_a_gqa_model_to_the_same_budget(name):
    model = StubDecoder()
    stats = (HeadCalibrator(model).collect_many([{"input_ids": ids()}])
             if needs_calibration("head", name) else None)
    selector = GQAHeadSelector(HEAD_BASELINES[name](50))
    kept = prune_model_attention(model, selector, stats_by_layer=stats)
    assert set(kept.values()) == {4}
    with torch.no_grad():
        assert model(ids()).shape == (2, 5, 16)


def test_registry_kwargs_reach_the_selector():
    selector = FFN_BASELINES["random"](50, seed=7, round_to_multiple=8)
    assert selector.seed == 7 and selector.round_to_multiple == 8
