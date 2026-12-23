"""`GQAHeadSelector` and the grouped-query-aware head scores."""
import pytest
import torch

from prunelib.transformer import (
    ActivationAwareHeadSelector, AttentionHeadAnalyzer, GQAHeadSelector, HeadCalibrator,
    HeadContext, HeadImportanceSelector, OVNormHeadSelector, RedundantHeadSelector,
    expand_kv_heads, ov_norms, prune_attention_layer, prune_model_attention,
)
from conftest import StubDecoder


def ids():
    return torch.tensor([[3, 4, 5, 6, 7], [8, 9, 10, 11, 12]])


class FixedScores(HeadImportanceSelector):
    def __init__(self, scores, prune_percent, min_keep=1):
        super().__init__(prune_percent, min_keep)
        self.scores = torch.tensor(scores, dtype=torch.float32)

    def importance(self, ctx):
        return self.scores


def ctx_of(model, layer=0, kv=2, heads=8):
    attn = model.layers[layer].self_attn
    return HeadContext.from_layers(attn.q_proj, attn.k_proj, attn.v_proj, attn.o_proj, heads,
                                   num_kv_heads=kv)


def test_within_group_keeps_the_same_top_heads_in_every_group(decoder):
    scores = [0, 1, 2, 3, 7, 6, 5, 4]  # group 0 = heads 0-3, group 1 = heads 4-7
    keep = GQAHeadSelector(FixedScores(scores, 50)).select(ctx_of(decoder))
    assert keep == [2, 3, 4, 5]  # top-2 of each group


def test_group_granularity_keeps_whole_groups_by_summed_score(decoder):
    scores = [0, 1, 2, 3, 7, 6, 5, 4]  # group 1 sums to 22, group 0 to 6
    keep = GQAHeadSelector(FixedScores(scores, 50), granularity="group").select(ctx_of(decoder))
    assert keep == [4, 5, 6, 7]


def test_group_reduction_changes_which_group_wins(decoder):
    scores = [9, 0, 0, 0, 3, 3, 3, 3]  # sum favours group 1, max favours group 0
    base = FixedScores(scores, 50)
    ctx = ctx_of(decoder)
    assert GQAHeadSelector(base, "group", reduce="sum").select(ctx) == [4, 5, 6, 7]
    assert GQAHeadSelector(base, "group", reduce="max").select(ctx) == [0, 1, 2, 3]


@pytest.mark.filterwarnings("ignore:GQAHeadSelector")  # these percentages are deliberately unreachable
@pytest.mark.parametrize("granularity", ["within_group", "group"])
@pytest.mark.parametrize("percent", [10, 25, 50, 75, 90])
def test_every_selection_is_a_valid_grouped_layout(decoder, granularity, percent):
    scores = torch.rand(8).tolist()
    keep = GQAHeadSelector(FixedScores(scores, percent), granularity).select(ctx_of(decoder))
    per_group = {}
    for h in keep:
        per_group.setdefault(h // 4, []).append(h)
    assert len({len(v) for v in per_group.values()}) == 1
    assert keep == sorted(keep) and len(keep) >= 1


@pytest.mark.filterwarnings("ignore:GQAHeadSelector")
def test_min_keep_is_respected_per_group(decoder):
    keep = GQAHeadSelector(FixedScores(list(range(8)), 95, min_keep=6)).select(ctx_of(decoder))
    assert len(keep) >= 6


def test_multi_head_layers_defer_to_the_base_selector(model):
    attn = model.encoder.layer[0].attention
    inner = getattr(attn, "self")
    ctx = HeadContext.from_layers(inner.query, inner.key, inner.value, attn.output.dense, 2)
    base = FixedScores([0.1, 0.9], 50)
    assert GQAHeadSelector(base).select(ctx) == base.select(ctx) == [1]


def test_wrapping_a_selector_without_scores_is_refused():
    with pytest.raises(TypeError, match="scoring selector"):
        GQAHeadSelector(RedundantHeadSelector(50))


def test_unknown_options_are_refused():
    base = FixedScores([0.0] * 8, 50)
    with pytest.raises(ValueError, match="granularity"):
        GQAHeadSelector(base, granularity="rows")
    with pytest.raises(ValueError, match="reduce"):
        GQAHeadSelector(base, reduce="median")


def test_expand_kv_heads_repeats_each_block_for_its_group():
    w = torch.arange(2 * 3 * 5, dtype=torch.float32).reshape(6, 5)  # 2 kv heads, head_dim 3
    out = expand_kv_heads(w, num_kv_heads=2, num_heads=6)  # group size 3
    assert out.shape == (18, 5)
    for h in range(6):
        assert torch.equal(out[h * 3:(h + 1) * 3], w[(h // 3) * 3:(h // 3 + 1) * 3])
    assert expand_kv_heads(w, 2, 2) is w


def test_ov_norms_pair_each_query_head_with_the_value_block_it_reads(decoder):
    attn = decoder.layers[0].self_attn
    norms = ov_norms(attn.v_proj.weight, attn.o_proj.weight, 8, num_kv_heads=2)
    for h in range(8):
        v = attn.v_proj.weight[(h // 4) * 4:(h // 4 + 1) * 4]      # (head_dim, hidden)
        o = attn.o_proj.weight[:, h * 4:(h + 1) * 4]               # (hidden, head_dim)
        assert torch.allclose(norms[h], (o @ v).norm(), atol=1e-5)


def test_ov_norm_selector_and_analyzer_agree_on_a_gqa_layer(decoder):
    ctx = ctx_of(decoder)
    scores = OVNormHeadSelector(50).importance(ctx)
    assert scores.shape == (8,)
    assert torch.allclose(torch.tensor(AttentionHeadAnalyzer(decoder).compute_ov_norms(0)), scores,
                          atol=1e-5)
    assert AttentionHeadAnalyzer(decoder).compute_ov_similarity(0).shape == (8, 8)


def test_redundant_head_selector_runs_on_a_gqa_context(decoder):
    keep = RedundantHeadSelector(50).select(ctx_of(decoder))
    assert len(keep) == 4  # valid-layout enforcement is GQAHeadSelector's job, not this one's


def test_head_context_validates_the_grouped_layout(decoder):
    attn = decoder.layers[0].self_attn
    with pytest.raises(ValueError, match="share"):
        HeadContext.from_layers(attn.q_proj, attn.k_proj, attn.v_proj, attn.o_proj, 8, num_kv_heads=3)
    with pytest.raises(ValueError, match="key projection"):
        HeadContext.from_layers(attn.q_proj, attn.k_proj, attn.v_proj, attn.o_proj, 8, num_kv_heads=4)


def test_activation_aware_selection_end_to_end_on_gqa(decoder):
    stats = HeadCalibrator(decoder).collect([{"input_ids": ids()}], 0)
    selector = GQAHeadSelector(ActivationAwareHeadSelector(50))
    kept = prune_attention_layer(decoder, 0, selector, stats=stats)
    assert kept == 4
    attn = decoder.layers[0].self_attn
    assert attn.q_proj.out_features == 16 and attn.k_proj.out_features == 8
    with torch.no_grad():
        assert decoder(ids()).shape == (2, 5, 16)


def test_prune_model_attention_uniform_cuts_every_layer_validly(decoder):
    kept = prune_model_attention(decoder, GQAHeadSelector(OVNormHeadSelector(50)))
    assert kept == {0: 4, 1: 4, 2: 4}
    with torch.no_grad():
        assert decoder(ids()).shape == (2, 5, 16)


def test_group_granularity_shrinks_the_kv_projections(decoder):
    prune_model_attention(decoder, GQAHeadSelector(OVNormHeadSelector(50), granularity="group"))
    for layer in decoder.layers:
        assert layer.self_attn.k_proj.out_features == 4  # 1 of 2 kv heads left
        assert layer.self_attn.q_proj.out_features == 16
        assert layer.self_attn.num_key_value_groups == 4


def test_global_allocation_is_refused_for_gqa_before_anything_is_cut(decoder):
    before = [p.clone() for p in decoder.parameters()]
    with pytest.raises(ValueError, match="grouped-query"):
        prune_model_attention(decoder, OVNormHeadSelector(50), allocation="global")
    for old, new in zip(before, decoder.parameters()):
        assert torch.equal(old, new)


def test_a_plain_selector_that_breaks_the_groups_fails_loudly(decoder):
    # Unwrapped OV-norm top-k can keep 3 heads of one group and 1 of the other.
    selector = FixedScores([9, 8, 7, 0, 6, 0, 0, 0], 50)
    with pytest.raises(ValueError, match="same number of query heads"):
        prune_attention_layer(decoder, 0, selector)


def test_mixed_models_keep_working_when_only_some_layers_are_pruned():
    model = StubDecoder()
    prune_model_attention(model, GQAHeadSelector(OVNormHeadSelector(50)), layer_indices=[1])
    assert model.layers[0].self_attn.q_proj.out_features == 32
    assert model.layers[1].self_attn.q_proj.out_features == 16
    with torch.no_grad():
        assert model(ids()).shape == (2, 5, 16)


def test_an_unreachable_percentage_warns_with_the_realized_cut():
    model = StubDecoder(num_heads=8, num_kv_heads=4, head_dim=4)   # group size 2
    ctx = ctx_of(model, kv=4)
    selector = GQAHeadSelector(FixedScores(list(range(8)), 25))     # 25% asked; only 0%/50% exist
    with pytest.warns(UserWarning, match=r"asked to prune 25% .* prunes 0% .*8 of 8 kept"):
        assert selector.select(ctx) == list(range(8))


def test_a_reachable_percentage_does_not_warn(decoder, recwarn):
    GQAHeadSelector(FixedScores(list(range(8)), 50)).select(ctx_of(decoder))
    assert not [w for w in recwarn if "GQAHeadSelector" in str(w.message)]


def test_the_warning_tolerance_is_configurable():
    model = StubDecoder(num_heads=8, num_kv_heads=4, head_dim=4)
    ctx = ctx_of(model, kv=4)
    quiet = GQAHeadSelector(FixedScores(list(range(8)), 25), tolerance=30)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        quiet.select(ctx)
