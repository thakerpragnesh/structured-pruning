"""Removing query heads from a grouped-query attention layer.

The oracle throughout is zero-ablation: removing head `h` must give the same
model output as running the original model with head `h`'s slice of the
output projection's input forced to zero. Attention heads are independent
until `o_proj`, so that equivalence is exact -- and it fails if the surgery
mis-slices a key/value head, breaks the head-to-group mapping, or forgets
that the group size changed.
"""
import pytest
import torch

from prunelib.transformer import (
    AttentionSurgeon, HeadCalibrator, prune_attention_heads,
)
from conftest import StubDecoder


def ids():
    return torch.tensor([[3, 4, 5, 6, 7], [8, 9, 10, 11, 12]])


def zero_ablated_output(model, layer_idx, dropped_heads, head_dim):
    """`model(ids)` with `dropped_heads` of one layer silenced at `o_proj`."""
    o_proj = model.layers[layer_idx].self_attn.o_proj
    cols = torch.cat([torch.arange(h * head_dim, (h + 1) * head_dim) for h in dropped_heads])

    def hook(_module, args):
        x = args[0].clone()
        x[..., cols] = 0
        return (x,)

    handle = o_proj.register_forward_pre_hook(hook)
    try:
        with torch.no_grad():
            return model(ids())
    finally:
        handle.remove()


def test_dropping_equal_counts_from_each_group_equals_zero_ablation(decoder):
    drop = [0, 3, 4, 7]  # two from group 0 (heads 0-3), two from group 1 (heads 4-7)
    expected = zero_ablated_output(decoder, 1, drop, head_dim=4)

    kept = prune_attention_heads(decoder, 1, drop)

    attn = decoder.layers[1].self_attn
    assert kept == 4
    assert attn.q_proj.out_features == 4 * 4
    assert attn.o_proj.in_features == 4 * 4
    assert attn.k_proj.out_features == 2 * 4 and attn.v_proj.out_features == 2 * 4  # groups intact
    assert attn.num_key_value_groups == 2  # 4 heads over 2 key/value heads
    with torch.no_grad():
        assert torch.allclose(decoder(ids()), expected, atol=1e-6)


def test_dropping_a_whole_group_removes_its_key_value_head_too(decoder):
    drop = [0, 1, 2, 3]
    expected = zero_ablated_output(decoder, 0, drop, head_dim=4)

    prune_attention_heads(decoder, 0, drop)

    attn = decoder.layers[0].self_attn
    assert attn.q_proj.out_features == 4 * 4
    assert attn.k_proj.out_features == 1 * 4 and attn.v_proj.out_features == 1 * 4
    assert attn.num_key_value_groups == 4  # unchanged: 4 query heads per key/value head
    with torch.no_grad():
        assert torch.allclose(decoder(ids()), expected, atol=1e-6)


def test_dropping_a_group_in_the_middle_keeps_the_right_key_value_heads():
    model = StubDecoder(num_kv_heads=4, num_heads=8, head_dim=4)  # group size 2
    drop = [2, 3]  # group 1 of 4
    expected = zero_ablated_output(model, 0, drop, head_dim=4)
    old_k = model.layers[0].self_attn.k_proj.weight.data.clone()

    prune_attention_heads(model, 0, drop)

    new_k = model.layers[0].self_attn.k_proj.weight.data
    assert torch.equal(new_k, torch.cat([old_k[0:4], old_k[8:16]]))  # groups 0, 2, 3 survive
    with torch.no_grad():
        assert torch.allclose(model(ids()), expected, atol=1e-6)


def test_unequal_counts_per_group_are_refused_with_the_counts(decoder):
    with pytest.raises(ValueError, match=r"same number of query heads.*\{0: 3, 1: 4\}"):
        prune_attention_heads(decoder, 0, [0])


def test_a_refused_cut_leaves_the_layer_untouched(decoder):
    before = [p.clone() for p in decoder.layers[0].self_attn.parameters()]
    with pytest.raises(ValueError):
        prune_attention_heads(decoder, 0, [0, 1, 4])
    for old, new in zip(before, decoder.layers[0].self_attn.parameters()):
        assert torch.equal(old, new)
    assert decoder.layers[0].self_attn.num_key_value_groups == 4


def test_removing_every_head_is_refused(decoder):
    with pytest.raises(ValueError, match="every head"):
        prune_attention_heads(decoder, 0, list(range(8)))


def test_out_of_range_head_is_refused(decoder):
    with pytest.raises(ValueError, match="out-of-range"):
        prune_attention_heads(decoder, 0, [8])


def test_plain_resize_points_at_resize_grouped_for_a_gqa_layer(decoder):
    q, k, v, o = (getattr(decoder.layers[0].self_attn, n) for n in
                  ("q_proj", "k_proj", "v_proj", "o_proj"))
    with pytest.raises(ValueError, match="resize_grouped"):
        AttentionSurgeon().resize(q, k, v, o, num_heads=8, head_indices=[0])


def test_resize_grouped_rejects_inconsistent_shapes(decoder):
    q, k, v, o = (getattr(decoder.layers[0].self_attn, n) for n in
                  ("q_proj", "k_proj", "v_proj", "o_proj"))
    surgeon = AttentionSurgeon()
    with pytest.raises(ValueError, match="key/value heads of size"):
        surgeon.resize_grouped(q, k, v, o, num_heads=8, num_kv_heads=4, head_indices=[0])
    with pytest.raises(ValueError, match="share"):
        surgeon.resize_grouped(q, k, v, o, num_heads=8, num_kv_heads=3, head_indices=[0])


def test_multi_head_resize_grouped_matches_plain_resize():
    """With one key/value head per query head, `resize_grouped` is `resize`."""
    model = StubDecoder(num_heads=4, num_kv_heads=4, head_dim=4)
    attn = model.layers[0].self_attn
    args = (attn.q_proj, attn.k_proj, attn.v_proj, attn.o_proj)
    plain = AttentionSurgeon().resize(*args, num_heads=4, head_indices=[1, 2])
    grouped = AttentionSurgeon().resize_grouped(*args, num_heads=4, num_kv_heads=4,
                                                head_indices=[1, 2])
    assert plain[4] == grouped[4] == 2 and grouped[5] == 2
    for a, b in zip(plain[:4], grouped[:4]):
        assert torch.equal(a.weight, b.weight)


def test_head_calibration_works_on_a_gqa_layer_with_a_non_square_output_projection(decoder):
    batches = [{"input_ids": ids()}]
    stats = HeadCalibrator(decoder).collect(batches, 0)
    assert stats.num_heads == 8 and stats.head_dim == 4
    assert stats.context_mean.shape == (8, 4)


def test_bias_compensation_adds_the_dropped_heads_mean_contribution():
    model = StubDecoder(o_bias=True)
    batches = [{"input_ids": ids()}]
    stats = HeadCalibrator(model).collect(batches, 0)
    attn = model.layers[0].self_attn
    old_w, old_b = attn.o_proj.weight.data.clone(), attn.o_proj.bias.data.clone()
    drop = [0, 3, 4, 7]

    prune_attention_heads(model, 0, drop, stats=stats, compensate_bias=True)

    cols = torch.cat([torch.arange(h * 4, (h + 1) * 4) for h in drop])
    expected = old_b + old_w[:, cols] @ stats.context_mean[drop].reshape(-1)
    assert torch.allclose(attn.o_proj.bias.data, expected, atol=1e-5)


def block_mean_output(model, layer_idx=0):
    """Mean over every token of one attention block's output."""
    captured = []
    handle = model.layers[layer_idx].self_attn.register_forward_hook(
        lambda _m, _i, out: captured.append(out.detach().mean(dim=(0, 1)))
    )
    try:
        with torch.no_grad():
            model(ids())
    finally:
        handle.remove()
    return captured[0]


def test_compensated_cut_preserves_the_blocks_mean_output_and_an_uncompensated_one_does_not():
    drop = [0, 3, 4, 7]
    results = {}
    for compensate in (False, True):
        torch.manual_seed(0)
        model = StubDecoder(o_bias=True)
        before = block_mean_output(model)
        stats = HeadCalibrator(model).collect([{"input_ids": ids()}], 0)
        prune_attention_heads(model, 0, drop, stats=stats, compensate_bias=compensate)
        results[compensate] = (before, block_mean_output(model))

    before, after = results[True]
    assert torch.allclose(before, after, atol=1e-5)  # calibration data == evaluation data
    before, after = results[False]
    assert not torch.allclose(before, after, atol=1e-3)
