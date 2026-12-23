"""One call for the standard "prune a decoder LLM" recipe, so a script, a
notebook and a test all run exactly the same steps.

The order is the one KT.md section 4 insists on:

1. **Heads first.** Calibrate on the dense model (only if the criterion
   needs it), cut every layer's heads uniformly, wrapped in
   `GQAHeadSelector` so a grouped-query model stays a valid model.
2. **Re-calibrate**, because the head cut changes every downstream FFN's
   input, then cut each layer's FFN neurons.

Criteria are named by the `selection.baselines` registries (`"random"`,
`"magnitude"`, `"inout"`, `"activation"`, `"fluctuation"` for the FFN;
`"random"`, `"magnitude"`, `"ovnorm"`, `"activation"`, `"activation_std"`,
`"gradient"` for heads), which is what makes "the same budget, a different
criterion" a one-word change in a comparison table.

Allocation is uniform: every layer loses `percent` of its heads / neurons.
(Global ranking is refused for grouped-query heads, see
`allocation.GlobalAllocation`, and a model-wide FFN ranking is a different
experiment; call `prune_model_ffn(..., allocation="global")` directly.)
"""
from ..measurement.ffn_calibration import FFNCalibrator
from ..measurement.head_calibration import HeadCalibrator
from ..models.adapters import resolve_adapter
from ..selection.baselines import FFN_BASELINES, HEAD_BASELINES, needs_calibration
from ..selection.head_selectors import GQAHeadSelector
from .workflow import prune_model_attention, prune_model_ffn


def _factory(registry, kind, name):
    if name not in registry:
        raise ValueError(f"unknown {kind} method {name!r}; choose from {sorted(registry)}")
    return registry[name]


def prune_llm(model, batches, head_method: str = "ovnorm", head_percent: float = 0.0,
              ffn_method: str = "inout", ffn_percent: float = 0.0,
              granularity: str = "within_group", round_to_multiple: int = 1, seed: int = 0,
              compensate_bias: bool = False, adapter=None, min_keep: int = 1) -> dict:
    """Prune `model` in place and return what is left:
    `{"heads": {layer: n}, "kv_heads": {layer: n}, "ffn": {layer: n}}`
    (a part is empty when its percent is 0).

    `batches` are model-ready calibration batches (see
    `perplexity.calibration_batches`; they must carry `labels` if
    `head_method="gradient"`). They are only read when a chosen criterion
    needs calibration, or when `compensate_bias` is set -- which requires
    a bias to fold into, so it raises on bias-free Llama/Qwen blocks.

    `round_to_multiple` aligns the FFN width (see `budget.aligned_count`);
    head counts are not aligned, because whole-head surgery leaves `head_dim`
    alone. `seed` drives the `"random"` criteria only.
    """
    head_make = _factory(HEAD_BASELINES, "head", head_method)
    ffn_make = _factory(FFN_BASELINES, "ffn", ffn_method)
    adapter = resolve_adapter(model, adapter)
    report = {"heads": {}, "kv_heads": {}, "ffn": {}}

    if head_percent > 0:
        need = needs_calibration("head", head_method)
        stats = grads = None
        if need == "stats" or compensate_bias:
            stats = HeadCalibrator(model, adapter).collect_many(batches)
        if need == "gradient":
            grads = HeadCalibrator(model, adapter).collect_gradient_importance(batches)
        kwargs = {"seed": seed} if head_method == "random" else {}
        selector = GQAHeadSelector(head_make(head_percent, min_keep=min_keep, **kwargs), granularity)
        report["heads"] = prune_model_attention(
            model, selector, adapter=adapter, stats_by_layer=stats,
            gradient_importance_by_layer=grads, compensate_bias=compensate_bias,
        )
        report["kv_heads"] = {i: adapter.num_key_value_heads(i) for i in report["heads"]}

    if ffn_percent > 0:
        stats = None
        if needs_calibration("ffn", ffn_method) == "stats" or compensate_bias:
            stats = FFNCalibrator(model, adapter).collect_many(batches)
        kwargs = {"seed": seed} if ffn_method == "random" else {}
        selector = ffn_make(ffn_percent, min_keep=min_keep, round_to_multiple=round_to_multiple,
                            **kwargs)
        report["ffn"] = prune_model_ffn(
            model, selector, adapter=adapter, stats_by_layer=stats, compensate_bias=compensate_bias,
        )
    return report
