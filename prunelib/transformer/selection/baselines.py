"""Baseline criteria for comparison.

A pruning method is only as convincing as what it beats. Every method in the
paper's comparison table must run under the *same* budget (`prune_percent`),
the same granularity and the same evaluation, so the baselines live next to
the criteria they are compared with and share their interface: a
`NeuronSelector` or `HeadSelector` handed to `prune_model_ffn` /
`prune_model_attention` (wrap a head selector in `GQAHeadSelector` for
grouped-query models).

New here:

- `RandomNeuronSelector`, `RandomHeadSelector` -- the floor. A method that
  does not clearly beat random selection at the same budget has found
  nothing. Seeded, and different per layer, so a sweep is reproducible.
- `MagnitudeHeadSelector` -- the weight-norm baseline for heads: the
  p-norm of a head's own parameters (its query rows and output columns; key
  and value belong to a whole group under grouped-query attention).
- `FluctuationNeuronSelector` -- the fluctuation metric of FLAP (An et al.,
  "Fluctuation-based Adaptive Structured Pruning for Large Language Models",
  2024), `Var(a_i) * ||W_out[:, i]||^2`: a neuron whose activation barely
  varies can be replaced by a constant, which bias compensation does for
  free, so only its fluctuation is worth keeping. Written from the paper's
  formula with this package's own statistics; it has not been checked against
  the authors' code, and FLAP's other component (adaptive per-layer
  budgets) is not reproduced -- allocation here is `uniform` or `global`.

Already in the package and meant to be used as baselines:

- FFN magnitude: `SaliencySelector(LpNormScorer(p), ...)`;
  in/out norm: `InOutNormSelector`; activation magnitude (the idea behind
  activation-based criteria such as Minitron's): `ActivationAwareSelector`.
- Heads: `OVNormHeadSelector` (weights), `ActivationAwareHeadSelector`
  (`statistic="rms"`, or `"std"`, the fluctuation of a head's output after
  mean compensation -- this package's analogue of the FLAP idea for
  heads), `GradientHeadSelector` (Michel et al., 2019).

`FFN_BASELINES` / `HEAD_BASELINES` name them all for scripts: each maps a
name to a factory `(prune_percent, **kwargs) -> selector`, and
`needs_calibration(name)` says what has to be measured first.
"""
import torch

from .context import FFNContext, HeadContext
from .ffn_selectors import (
    ActivationAwareSelector, ImportanceSelector, InOutNormSelector, SaliencySelector,
)
from .head_selectors import (
    ActivationAwareHeadSelector, GradientHeadSelector, HeadImportanceSelector,
    OVNormHeadSelector,
)
from ..analysis.scoring import LpNormScorer


def _layer_generator(seed: int, layer_index) -> torch.Generator:
    """A generator that is fixed by `(seed, layer)`: re-running a sweep
    reproduces it, and layers do not all draw the same numbers."""
    generator = torch.Generator()
    generator.manual_seed(int(seed) * 1_000_003 + int(layer_index or 0))
    return generator


class RandomNeuronSelector(ImportanceSelector):
    """Keeps a random subset of FFN neurons (uniformly, without replacement)."""

    def __init__(self, prune_percent: float, seed: int = 0, min_keep: int = 1,
                 round_to_multiple: int = 1):
        super().__init__(prune_percent, min_keep, round_to_multiple)
        self.seed = seed

    def importance(self, ctx: FFNContext) -> torch.Tensor:
        return torch.rand(ctx.num_neurons, generator=_layer_generator(self.seed, ctx.layer_index))


class RandomHeadSelector(HeadImportanceSelector):
    """Keeps a random subset of attention heads. Wrap in `GQAHeadSelector`
    for grouped-query layers so the subset is a valid layout."""

    def __init__(self, prune_percent: float, seed: int = 0, min_keep: int = 1,
                 round_to_multiple: int = 1):
        super().__init__(prune_percent, min_keep, round_to_multiple)
        self.seed = seed

    def importance(self, ctx: HeadContext) -> torch.Tensor:
        return torch.rand(ctx.num_heads, generator=_layer_generator(self.seed, ctx.layer_index))


class MagnitudeHeadSelector(HeadImportanceSelector):
    """Scores a head by the p-norm of its own parameters: its rows of the
    query projection and its columns of the output projection,
    `(||W_Q[h]||_p^p + ||W_O[:, h]||_p^p)^(1/p)`.

    Key and value projections are left out on purpose: under grouped-query
    attention they are shared by a whole group, so they say nothing about one
    head. Needs no data.
    """

    def __init__(self, prune_percent: float, p: float = 2.0, min_keep: int = 1,
                 round_to_multiple: int = 1):
        super().__init__(prune_percent, min_keep, round_to_multiple)
        self.p = p

    def importance(self, ctx: HeadContext) -> torch.Tensor:
        heads, head_dim = ctx.num_heads, ctx.head_dim
        query = ctx.query_weight.detach().float().reshape(heads, -1)
        output = ctx.output_weight.detach().float().reshape(-1, heads, head_dim)
        output = output.permute(1, 0, 2).reshape(heads, -1)
        both = torch.cat([query, output.to(query.device)], dim=1)
        return torch.linalg.vector_norm(both, ord=self.p, dim=1)


class FluctuationNeuronSelector(ImportanceSelector):
    """FLAP's fluctuation metric for FFN neurons: `Var(a_i) * ||W_out[:, i]||^2`.

    `Var(a_i)` is the neuron's variance over the calibration tokens, from
    `CalibrationStats` (`rms^2 - mean^2`). Pair it with `compensate_bias=True`
    where the block has an output bias: that restores the removed neurons'
    *mean*, so the variance is exactly what is left to lose. For bias-free
    blocks (Llama, Qwen) compensation is unavailable and this is just a
    variance-weighted norm. Requires calibration.
    """

    def importance(self, ctx: FFNContext) -> torch.Tensor:
        stats = ctx.require_stats(type(self).__name__)
        w_out = ctx.output_weight.detach().float()
        col_sq = w_out.square().sum(dim=0)
        variance = (stats.rms.square() - stats.mean.square()).clamp_min(0)
        return variance.to(col_sq.device, col_sq.dtype) * col_sq


FFN_BASELINES = {
    "random": lambda pct, **kw: RandomNeuronSelector(pct, **kw),
    "magnitude": lambda pct, **kw: SaliencySelector(LpNormScorer(2.0), pct, **kw),
    "inout": lambda pct, **kw: InOutNormSelector(pct, **kw),
    "activation": lambda pct, **kw: ActivationAwareSelector(pct, **kw),
    "fluctuation": lambda pct, **kw: FluctuationNeuronSelector(pct, **kw),
}

HEAD_BASELINES = {
    "random": lambda pct, **kw: RandomHeadSelector(pct, **kw),
    "magnitude": lambda pct, **kw: MagnitudeHeadSelector(pct, **kw),
    "ovnorm": lambda pct, **kw: OVNormHeadSelector(pct, **kw),
    "activation": lambda pct, **kw: ActivationAwareHeadSelector(pct, statistic="rms", **kw),
    "activation_std": lambda pct, **kw: ActivationAwareHeadSelector(pct, statistic="std", **kw),
    "gradient": lambda pct, **kw: GradientHeadSelector(pct, **kw),
}

# What each baseline must have measured before it can score:
# "stats" = a calibration pass (FFNCalibrator / HeadCalibrator.collect),
# "gradient" = HeadCalibrator.collect_gradient_importance, None = weights only.
_NEEDS = {
    ("ffn", "activation"): "stats", ("ffn", "fluctuation"): "stats",
    ("head", "activation"): "stats", ("head", "activation_std"): "stats",
    ("head", "gradient"): "gradient",
}


def needs_calibration(kind: str, name: str):
    """`"stats"`, `"gradient"` or `None` for a baseline of `kind` (`"ffn"` or
    `"head"`)."""
    table = {"ffn": FFN_BASELINES, "head": HEAD_BASELINES}
    if kind not in table or name not in table[kind]:
        raise ValueError(f"unknown {kind} baseline {name!r}; choose from "
                         f"{sorted(table.get(kind, {}))}")
    return _NEEDS.get((kind, name))
