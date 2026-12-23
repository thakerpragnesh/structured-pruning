"""`round_to_multiple`: pruned widths that land on a hardware-friendly size."""
import pytest
import torch

from prunelib.transformer import (
    FFNContext, InOutNormSelector, OVNormHeadSelector, SaliencySelector, LpNormScorer, keep_count,
    prune_model_ffn,
)
from prunelib.transformer.selection.budget import aligned_count
from conftest import StubDecoder


def test_default_leaves_counts_exactly_as_before():
    for units, pct, floor in [(768, 40, 1), (3072, 50, 1), (100, 99, 3), (7, 0, 1)]:
        assert keep_count(units, pct, floor) == keep_count(units, pct, floor, 1)
    assert keep_count(768, 40, 1) == 461  # the CHANGELOG 0.2.0 case: round, not truncate


@pytest.mark.parametrize("units,pct,multiple,expected", [
    (3072, 50, 64, 1536),   # already aligned
    (3072, 55, 64, 1408),   # 1382 -> 1408 (1382 / 64 = 21.6)
    (3072, 90, 64, 320),    # 307 -> 320 (307/64 = 4.8)
    (3072, 97, 64, 64),     # 92 -> 64 (92/64 = 1.4)
    (100, 50, 8, 48),       # 50 -> 48
    (100, 47, 8, 56),       # 53 -> 56
    (100, 50, 4, 52),       # 50/4 = 12.5, halves round up -> 52
])
def test_the_count_moves_to_the_nearest_multiple(units, pct, multiple, expected):
    got = keep_count(units, pct, 1, multiple)
    assert got == expected and got % multiple == 0


def test_the_count_never_leaves_the_allowed_range():
    assert keep_count(100, 99, 1, 64) == 64        # rounds 1 -> 0, clamped up to the first multiple
    assert keep_count(100, 1, 1, 64) == 64         # 99 -> 128 would exceed 100; capped at 64
    assert keep_count(130, 1, 1, 64) == 128
    assert keep_count(3072, 99, 100, 64) == 128    # min_keep=100 -> smallest multiple >= 100


def test_a_layer_with_no_aligned_size_gets_the_plain_count():
    assert keep_count(48, 50, 1, 64) == 24         # narrower than one multiple: nothing to align to
    assert keep_count(100, 50, 70, 64) == 70       # min_keep above the only multiple (64) allowed


def test_asking_for_no_pruning_never_prunes_even_an_unaligned_layer():
    assert keep_count(770, 0, 1, 64) == 770
    assert aligned_count(770, 770, 1, 64) == 770


def test_validation():
    for bad in (0, -8, 2.5, "8"):
        with pytest.raises(ValueError, match="round_to_multiple"):
            SaliencySelector(LpNormScorer(2), 50, round_to_multiple=bad)


@pytest.mark.parametrize("make", [
    lambda m: SaliencySelector(LpNormScorer(2), 50, round_to_multiple=m),
    lambda m: InOutNormSelector(50, round_to_multiple=m),
])
def test_ffn_selectors_keep_an_aligned_number_of_neurons(decoder, make):
    kept = prune_model_ffn(decoder, make(8))
    assert set(kept.values()) == {16}   # 24 neurons at 50% = 12, nearest multiple of 8 is 16
    for layer in decoder.layers:
        assert layer.mlp.gate_proj.out_features == layer.mlp.up_proj.out_features == 16
        assert layer.mlp.down_proj.in_features == 16


def test_head_selectors_accept_it_too(decoder):
    from prunelib.transformer import HeadContext
    attn = decoder.layers[0].self_attn
    ctx = HeadContext.from_layers(attn.q_proj, attn.k_proj, attn.v_proj, attn.o_proj, 8,
                                  num_kv_heads=2)
    assert len(OVNormHeadSelector(40, round_to_multiple=4).select(ctx)) == 4   # 5 -> 4 (or 8)
    assert len(OVNormHeadSelector(40, round_to_multiple=1).select(ctx)) == 5


def test_global_allocation_aligns_every_layers_count():
    model = StubDecoder(intermediate=40, num_layers=4)
    kept = prune_model_ffn(model, InOutNormSelector(55, round_to_multiple=8), allocation="global",
                           min_keep_ratio=0.1)
    assert all(n % 8 == 0 and 8 <= n <= 40 for n in kept.values()), kept
    for idx, n in kept.items():
        assert model.layers[idx].mlp.down_proj.in_features == n


def test_global_allocation_aligned_layers_still_keep_their_top_scoring_neurons():
    torch.manual_seed(3)
    model = StubDecoder(intermediate=40, num_layers=2)
    mlp = model.layers[0].mlp
    original_gate = mlp.gate_proj.weight.data.clone()
    scores = InOutNormSelector(50).importance(
        FFNContext.from_gated_layers(mlp.gate_proj, mlp.up_proj, mlp.down_proj))

    kept = prune_model_ffn(model, InOutNormSelector(50, round_to_multiple=8), allocation="global",
                           normalize="none")

    n = kept[0]
    assert n % 8 == 0
    survivors = torch.topk(scores, k=n).indices.sort().values
    assert torch.equal(model.layers[0].mlp.gate_proj.weight.data, original_gate[survivors])
