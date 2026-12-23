"""Attention-head selection strategies: which heads survive.

The head counterpart of `ffn_selectors.py`, and the piece that was missing
between `head_analysis` (diagnosis) and `attention_surgery` (compression):
`prune_attention_heads` takes raw head indices, so until now every caller
had to invent its own rule for choosing them. Each strategy here receives
a `HeadContext` and returns the sorted list of head indices to KEEP;
`workflow.prune_attention_layer` / `prune_model_attention` turn
that into surgery.

The criteria, in rough order of how much they know:

- `RedundantHeadSelector` -- structural redundancy: repeatedly drop the
  weaker head of the most similar remaining pair. `similarity="ov"`
  (default) compares OV circuits, `"query"` reproduces the thesis-era
  query-weight cosine of experiment 06, kept as the baseline it should be
  measured against.
- `OVNormHeadSelector` -- weights only: `||W_O[:, h] W_V[h]||_F`, how much
  the head *can* write into the residual stream.
- `ActivationAwareHeadSelector` -- calibrated: how much the head *does*
  write on real inputs (`head_calibration.HeadStats`).
- `GradientHeadSelector` -- loss-aware: how much the task loss depends on
  the head (Michel et al., 2019; `HeadCalibrator.collect_gradient_importance`).

Grouped-query attention (Llama, Qwen, Mistral) adds a constraint none of
the above knows about: a key/value head is shared by a group of query
heads, and every surviving group must keep the same number of them (see
`GQAHeadSelector`). Wrap any scoring selector in it to get a valid cut.

All but `RedundantHeadSelector` are `HeadImportanceSelector`s -- they
produce a per-head score -- which is what `prune_model_attention`'s
global allocation needs to rank heads across layers.
"""
import warnings
from abc import ABC, abstractmethod

import torch

from .budget import PruneBudgetMixin, keep_count
from .context import HeadContext
from ..analysis.head_analysis import flat_query_heads, ov_norms, ov_similarity


def _validated_keep(keep, num_heads: int) -> list:
    keep = sorted({int(h) for h in keep})
    out_of_range = [h for h in keep if h < 0 or h >= num_heads]
    if out_of_range:
        raise ValueError(
            f"Head selection contains out-of-range head indices {out_of_range[:5]} "
            f"for a layer with {num_heads} heads."
        )
    if not keep:
        raise ValueError(
            "Head selection would keep zero heads, which collapses the attention block. "
            "Lower `prune_percent`."
        )
    return keep


class HeadSelector(ABC):
    """Base contract: given a `HeadContext`, return the heads to KEEP."""

    @abstractmethod
    def select(self, ctx: HeadContext) -> list:
        """Return the sorted head indices to keep."""


class HeadImportanceSelector(PruneBudgetMixin, HeadSelector):
    """Shared machinery for every "score each head, keep the best" rule --
    the head counterpart of `ffn_selectors.ImportanceSelector`, sharing its
    budget arithmetic through `budget.PruneBudgetMixin`."""

    @abstractmethod
    def importance(self, ctx: HeadContext) -> torch.Tensor:
        """Return one importance score per head; higher survives."""

    def select(self, ctx: HeadContext) -> list:
        scores = self.importance(ctx)
        keep = torch.topk(scores, k=self.n_keep(ctx.num_heads)).indices
        return _validated_keep(keep.tolist(), ctx.num_heads)


class OVNormHeadSelector(HeadImportanceSelector):
    """Scores a head by the Frobenius norm of its OV circuit,
    `||W_O[:, h] @ W_V[h]||_F`.

    Needs no data. It bounds the head's possible contribution, since the
    attention weights in `ctx_h = softmax(...) @ V_h` are a convex
    combination and cannot amplify what `W_V`/`W_O` pass through. A small
    OV norm therefore means a head that cannot matter much, whatever it
    attends to. A large one says the head *could* matter, not that it does.
    """

    def importance(self, ctx: HeadContext) -> torch.Tensor:
        return ov_norms(ctx.value_weight_per_head(), ctx.output_weight, ctx.num_heads)


class ActivationAwareHeadSelector(HeadImportanceSelector):
    """Scores a head by the measured magnitude of what it writes on real
    inputs: `contribution_rms` (default) or `contribution_std` from
    `head_calibration.HeadStats`.

    Pick the statistic to match the cut: `"rms"` is the expected damage of
    deleting the head outright; `"std"` is the damage left after
    `compensate_bias=True` has restored the head's mean contribution. A
    head that writes a large but nearly constant vector scores high on the
    first and low on the second -- correctly, since compensation makes it
    almost free to remove.
    """

    def __init__(self, prune_percent: float, statistic: str = "rms", min_keep: int = 1,
                 round_to_multiple: int = 1):
        super().__init__(prune_percent, min_keep, round_to_multiple)
        if statistic not in ("rms", "std"):
            raise ValueError(f"statistic must be 'rms' or 'std', got {statistic!r}")
        self.statistic = statistic

    def importance(self, ctx: HeadContext) -> torch.Tensor:
        stats = ctx.require_stats(type(self).__name__)
        return getattr(stats, f"contribution_{self.statistic}").float()


class GradientHeadSelector(HeadImportanceSelector):
    """Scores a head by Michel et al.'s gradient importance
    `E_x |dL(x)/d xi_h|` (see `head_calibration.HeadCalibrator.collect_gradient_importance`).

    The only criterion here that sees the task loss: a head can write a
    large, varied signal that the classifier simply ignores, which every
    magnitude criterion would protect and this one will not. It is a
    first-order estimate of the loss change from masking the head, so it is
    most trustworthy for small cuts; for large ones, prune iteratively and
    re-measure.
    """

    def importance(self, ctx: HeadContext) -> torch.Tensor:
        return ctx.require_gradient_importance(type(self).__name__).float()


def _ov_similarity_and_strength(ctx: HeadContext):
    """OV-circuit cosine, ranked by OV norm: what heads *write*."""
    value = ctx.value_weight_per_head()
    sim = ov_similarity(value, ctx.output_weight, ctx.num_heads)
    return sim, ov_norms(value, ctx.output_weight, ctx.num_heads)


def _query_similarity_and_strength(ctx: HeadContext):
    """Query-weight cosine, ranked by query norm: where heads *look*."""
    heads = flat_query_heads(ctx.query_weight, ctx.num_heads)
    unit = torch.nn.functional.normalize(heads, p=2, dim=1)
    return unit @ unit.t(), torch.linalg.vector_norm(heads, dim=1)


# `similarity=` name -> ctx -> (pairwise similarity, per-head strength). A
# new redundancy signal is a new entry here, not a new branch in
# RedundantHeadSelector (Open/Closed) -- the same convention as the core
# `prunelib.distance.DISTANCE_METRICS` registry head distances use.
HEAD_SIMILARITIES = {
    "ov": _ov_similarity_and_strength,
    "query": _query_similarity_and_strength,
}


class RedundantHeadSelector(PruneBudgetMixin, HeadSelector):
    """Drops heads that duplicate another head, until `prune_percent` of
    the layer is gone (or, with `threshold`, until no remaining pair is at
    least that similar).

    Greedy: take the most similar pair of surviving heads, drop the weaker
    of the two (lower OV norm for `similarity="ov"`, lower query norm for
    `"query"`; ties drop the higher index), repeat. Re-picking from the
    survivors after every drop is what keeps a cluster of three
    near-identical heads from losing all three -- the third pair
    involving an already-dropped head is simply never considered.

    `similarity="ov"` compares what heads *write* (OV-circuit cosine,
    `head_analysis.ov_similarity`); `"query"` compares only where they look
    (the query-weight cosine experiment 06 plots), a weaker signal kept as
    the baseline to beat. Any key of `HEAD_SIMILARITIES` is accepted.
    """

    def __init__(self, prune_percent: float, similarity: str = "ov", threshold: float = None,
                 min_keep: int = 1, round_to_multiple: int = 1):
        super().__init__(prune_percent, min_keep, round_to_multiple)
        if similarity not in HEAD_SIMILARITIES:
            raise ValueError(
                f"similarity must be one of {sorted(HEAD_SIMILARITIES)}, got {similarity!r}"
            )
        if threshold is not None and not -1 <= threshold <= 1:
            raise ValueError(f"threshold is a cosine similarity, so must be in [-1, 1], got {threshold}")
        self.similarity = similarity
        self.threshold = threshold

    def select(self, ctx: HeadContext) -> list:
        num_heads = ctx.num_heads
        n_keep = self.n_keep(num_heads)
        sim, strength = HEAD_SIMILARITIES[self.similarity](ctx)
        sim = sim.detach().float().cpu().clone()
        strength = strength.detach().float().cpu().tolist()
        sim.fill_diagonal_(float("-inf"))

        alive = list(range(num_heads))
        while len(alive) > n_keep:
            sub = sim[alive][:, alive]
            flat = int(torch.argmax(sub))
            i, j = divmod(flat, len(alive))
            if self.threshold is not None and sub[i, j] < self.threshold:
                break
            a, b = sorted((alive[i], alive[j]))
            alive.remove(a if strength[a] < strength[b] else b)
        return _validated_keep(alive, num_heads)


class GQAHeadSelector(HeadSelector):
    """Makes a scoring selector respect grouped-query attention.

    In a grouped-query layer, query head `h` reads key/value head
    `h // group_size`. A cut is only a valid layer if the surviving query
    heads still split evenly over the surviving key/value heads, because
    the model reconstructs that mapping from a single integer, its group
    size. A plain top-k over per-head scores breaks that whenever it keeps
    three heads of one group and one of another. This selector scores heads
    with `base` (any `HeadImportanceSelector`, so OV norm, activation
    statistics and gradient importance all work unchanged) and keeps a set
    that is valid by construction:

    - `granularity="within_group"` (default): every group keeps the same
      number `r` of its best heads, `r = keep_count(group_size,
      base.prune_percent)` (at least 1). Key/value heads are untouched, so
      the KV cache keeps its size; only query heads and their `W_O` columns
      go. The result has `kv_heads * r` heads, which can differ from
      `base`'s own target by rounding, because every group must lose the
      same number.
    - `granularity="group"`: whole groups go. Groups are ranked by
      `reduce` of their heads' scores (`"sum"`, `"mean"` or `"max"`) and the
      best `keep_count(kv_heads, base.prune_percent)` survive with all
      their query heads, taking their key/value head with them, so the KV
      cache shrinks too. Coarse: with 8 key/value heads a step is 12.5%.

    With multi-head attention (`group_size == 1`) there is nothing to
    constrain, so it simply defers to `base`.

    **Granularity is coarse, and it can silently round a cut away.** The only
    valid cuts keep `r` of each group's `group_size` heads (or whole groups),
    so with a group size of 2 the reachable fractions are 0% and 50%: asking
    for 25% rounds to keeping everything. When the realized fraction misses
    the requested one by more than `tolerance` (default 5 points) this warns
    with both numbers, because a comparison table that says "25%" over a
    model that was not cut at all is the kind of error that survives review.

    Not a `HeadImportanceSelector`, deliberately: it has no per-head score
    to offer a model-wide ranking, and `allocation="global"` ranks heads
    independently, which would produce uneven groups. It is rejected there
    with that explanation; use uniform allocation.
    """

    GRANULARITIES = ("within_group", "group")
    REDUCTIONS = {
        "sum": lambda scores: scores.sum(dim=1),
        "mean": lambda scores: scores.mean(dim=1),
        "max": lambda scores: scores.max(dim=1).values,
    }

    def __init__(self, base: HeadImportanceSelector, granularity: str = "within_group",
                 reduce: str = "sum", tolerance: float = 5.0):
        if not isinstance(base, HeadImportanceSelector):
            raise TypeError(
                f"GQAHeadSelector wraps a scoring selector (a HeadImportanceSelector such as "
                f"OVNormHeadSelector), got {type(base).__name__}. A selector that produces no "
                "per-head score gives it nothing to rank groups or heads with."
            )
        if granularity not in self.GRANULARITIES:
            raise ValueError(f"granularity must be one of {self.GRANULARITIES}, got {granularity!r}")
        if reduce not in self.REDUCTIONS:
            raise ValueError(f"reduce must be one of {sorted(self.REDUCTIONS)}, got {reduce!r}")
        self.base = base
        self.granularity = granularity
        self.reduce = reduce
        self.tolerance = tolerance

    def _warn_if_off_target(self, ctx: HeadContext, kept: int) -> None:
        realized = 100 * (1 - kept / ctx.num_heads)
        if abs(realized - self.base.prune_percent) > self.tolerance:
            warnings.warn(
                f"GQAHeadSelector: asked to prune {self.base.prune_percent:g}% of heads, but with "
                f"{ctx.kv_heads} key/value heads of {ctx.group_size} query heads each the nearest "
                f"valid cut (granularity={self.granularity!r}) prunes {realized:g}% "
                f"({kept} of {ctx.num_heads} kept). Pick a percentage the layout can express.",
                stacklevel=3,
            )

    def select(self, ctx: HeadContext) -> list:
        if not ctx.is_grouped:
            return self.base.select(ctx)
        scores = self.base.importance(ctx).detach().float().cpu()
        per_group = scores.reshape(ctx.kv_heads, ctx.group_size)  # row g = group g's heads
        if self.granularity == "group":
            n_groups = keep_count(ctx.kv_heads, self.base.prune_percent, 1)
            ranked = self.REDUCTIONS[self.reduce](per_group)
            kept_groups = sorted(torch.topk(ranked, k=n_groups).indices.tolist())
            keep = [g * ctx.group_size + j for g in kept_groups for j in range(ctx.group_size)]
        else:
            floor = -(-self.base.min_keep // ctx.kv_heads)  # ceil: min_keep spread over groups
            per = keep_count(ctx.group_size, self.base.prune_percent, max(1, floor))
            top = torch.topk(per_group, k=per, dim=1).indices  # (kv_heads, per)
            keep = [g * ctx.group_size + int(j) for g in range(ctx.kv_heads) for j in top[g]]
        self._warn_if_off_target(ctx, len(keep))
        return _validated_keep(keep, ctx.num_heads)
