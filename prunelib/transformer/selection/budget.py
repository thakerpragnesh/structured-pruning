"""The pruning budget: how many units (FFN neurons, attention heads) a
`prune_percent` leaves standing.

Four selectors take a fractional budget -- `ImportanceSelector`,
`WeightClusterRedundancySelector`, `HeadImportanceSelector`,
`RedundantHeadSelector` -- and each used to validate and store it itself,
with the head selectors importing `ffn_selectors.py`'s private helpers to do
so. The rule is easy to get subtly wrong (CHANGELOG 0.2.0, bug 6: `int()`
truncation silently over-pruned), so it is written once, here, and the
selectors inherit it from `PruneBudgetMixin` instead of re-deriving it.
"""


def validate_budget(prune_percent: float, min_keep: int, round_to_multiple: int = 1) -> None:
    if not 0 <= prune_percent < 100:
        raise ValueError(
            f"prune_percent must be in [0, 100), got {prune_percent}. "
            "100 would delete every unit in the layer."
        )
    if min_keep < 1:
        raise ValueError(f"min_keep must be >= 1, got {min_keep}")
    if not isinstance(round_to_multiple, int) or round_to_multiple < 1:
        raise ValueError(f"round_to_multiple must be an integer >= 1, got {round_to_multiple!r}")


def aligned_count(keep: int, num_units: int, min_keep: int, multiple: int) -> int:
    """`keep` moved to the nearest multiple of `multiple` (halves round up),
    kept inside `[min_keep, num_units]`.

    Hardware wants this: a GEMM whose width is a multiple of 8 (fp16 tensor
    cores) or 64 (the tile size many INT8/INT4 kernels use) runs on the fast
    path, and a width of 3,070 does not. Moving the count by up to
    `multiple / 2` units is the whole price.

    The result is always a multiple unless none fits between the bounds
    (a layer narrower than `multiple`, or `min_keep` above its largest
    multiple); then the plain clamped count is returned rather than an
    impossible one. Leaving a layer untouched (`keep >= num_units`) stays
    untouched even when `num_units` is not itself a multiple: asking for no
    pruning must not prune.
    """
    keep = max(min_keep, min(num_units, keep))
    if multiple == 1 or keep >= num_units:
        return keep
    low = -(-min_keep // multiple) * multiple      # smallest allowed multiple
    high = (num_units // multiple) * multiple      # largest allowed multiple
    if low > high:
        return keep
    return max(low, min(high, int(keep / multiple + 0.5) * multiple))


def keep_count(num_units: int, prune_percent: float, min_keep: int,
               round_to_multiple: int = 1) -> int:
    """How many of `num_units` survive a `prune_percent` cut, floored at
    `min_keep` and capped at `num_units`; with `round_to_multiple > 1`, then
    aligned by `aligned_count`."""
    # round, not truncate. int() always truncates toward zero, so it
    # prunes one unit more than asked whenever the product isn't whole
    # -- e.g. 768 neurons at 40% keeps 460 rather than 461. Small per
    # layer, but it is a one-directional bias that compounds across a
    # whole-model sweep.
    keep = round(num_units * (1 - prune_percent / 100))
    return aligned_count(keep, num_units, min_keep, round_to_multiple)


class PruneBudgetMixin:
    """`prune_percent` / `min_keep` / `n_keep()` for any selector with a
    fractional budget. Validates at construction, so a bad budget fails
    where it was written, not at the first `select()`.

    `allocation.GlobalAllocation` reads `prune_percent`, `min_keep` and
    `round_to_multiple` off the selector, which is why they stay plain
    attributes.

    `round_to_multiple` (default 1: off) aligns the surviving count to a
    hardware-friendly width (see `aligned_count`). It belongs on FFN
    selectors, where width is a free choice; for attention heads it rounds
    the *head count*, which is rarely what a kernel cares about (head_dim
    is, and whole-head surgery never changes it).
    """

    def __init__(self, prune_percent: float, min_keep: int = 1, round_to_multiple: int = 1):
        validate_budget(prune_percent, min_keep, round_to_multiple)
        self.prune_percent = prune_percent
        self.min_keep = min_keep
        self.round_to_multiple = round_to_multiple

    def n_keep(self, num_units: int) -> int:
        return keep_count(num_units, self.prune_percent, self.min_keep, self.round_to_multiple)
