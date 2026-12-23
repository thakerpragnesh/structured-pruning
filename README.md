# structured-pruning

**`structured-pruning` is the library-first repo for pruning modern
(Transformer) architectures** — a pip-installable `prunelib` package plus
tested experiments, not a config.ini-driven pipeline you edit and run in
place. For CNN channel-pruning from my Ph.D. work — Max-3 saliency,
L1/SVD/K-means criteria, hybrid multi-criterion sequencing — the canonical
repo is [`pruning_framwork_v4`](https://github.com/thakerpragnesh/pruning_framwork_v4)
instead: that repo has all five criteria working and verified, where this
one has Max-k/L1/L2/random plus K-Means clustering selection (no SVD or
hybrid sequencing). This repo's actual job is the three things
below.

## What this repo is for

**1. Extending the same saliency and redundancy ideas to Transformers.**
`experiments/02` through `05` and the corresponding pieces of `prunelib/`
apply Max-k-style saliency to BERT FFN neurons, and Manhattan/Euclidean/
Cosine distance to attention heads — the CNN methods don't have a
Transformer equivalent anywhere else on my account. The calibration-aware
Transformer work from
[`transformer_pruning`](https://github.com/thakerpragnesh/transformer_pruning)
is now merged in as `prunelib.transformer` (see
[Transformer techniques](#transformer-techniques-prunelibtransformer) below),
so the earlier experiments `02`–`05` and the newer criteria share one
package and one test suite.

**2. A tested reference implementation of the mask-then-compress design.**
`prunelib/masking.py` implements the two-phase workflow — mask channels
during pruning via `torch.nn.utils.prune.custom_from_mask`, physically
compress once at the end — cleanly and with a real test suite (555 tests,
CI on every push). If you're implementing that pattern elsewhere
(including in `pruning_framwork_v4`, which arrived at a similar design
independently), this is a working, tested reference for it.

**3. Architecture-agnostic pruning plus quantization.** `prunelib/graph.py`
(with `propagation.py`, `group.py`, `op_rules.py` and `oneshot.py`) traces any `torch.fx`-traceable model and resolves which layers a prune
decision couples to (residual adds, squeeze-and-excitation gates, `cat`,
flatten-into-classifier, depthwise convs; channels on dim 1 of a conv's output or the last dim of a Linear's),
so pruning isn't limited to VGG's flat `.features`.
`prunelib/quantization.py` adds the thesis's three post-training
quantization methods (Float16, linear INT8, Fixed-Point32) as a separate
stage applied after pruning. Both are covered below.

**What's now redundant:** `archive/legacy_pipeline/` (moved there 2026-09-21,
formerly `legacy_pipeline/` at the repo root — see `LEGACY_PIPELINE_MIGRATION.md`)
was a corrected rebuild of `pruning_framwork_v4`'s original driver scripts,
done in parallel with this package. Since then, those same scripts got fixed
directly in `pruning_framwork_v4` itself — and more completely, since that
fix added K-means/SVD/hybrid sequencing that `legacy_pipeline` (whose config
only offers Max-k/L1/L2/random) never had. It moved under
`archive/` rather than staying at the top level to make that explicit: this
repo is `prunelib` plus the Transformer experiments first, with
`legacy_pipeline` kept only for its test suite and as a record of the
mask-then-compress design being applied to a full VGG16 — not as something
to run instead of `pruning_framwork_v4`, and not part of the library's public
surface (`from prunelib import ...` never touches it).

See `GITHUB_AUDIT.md` for the original bug-by-bug history of why this
package was built, and `KT.md` if you're extending the code here
specifically (the Transformer experiments or `prunelib/masking.py`).

## Install

```bash
pip install -e .                       # core: torch only
pip install -e ".[analysis]"           # + pandas, for NetworkSaliencyScanner.scan()
pip install -e ".[research]"           # + datasets/accelerate/sklearn/matplotlib, for experiments/research
pip install -e ".[dev,transformer-experiments,vision-experiments,research]"   # everything CI runs
```

On an NVIDIA GPU, install a CUDA build of PyTorch first, choosing the CUDA
version your driver supports (`nvidia-smi`; see pytorch.org), then the package:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu132
pip install -e ".[dev,transformer-experiments,vision-experiments]"
```

Every experiment runs on the GPU when there is one and prints `device: cuda`
(`--device cpu` forces the CPU). For Colab or Kaggle, open
`notebooks/run_on_colab_kaggle.ipynb`. It clones the repo, runs the tests
and smoke runs on the GPU, then runs a resumable VGG16 / CIFAR-10 sweep.

## Quickstart

```bash
python experiments/00_demo.py
```

```
prune fraction: 50%  (64 -> 32 channels)
params:  38,848 -> 19,456  (49.9% reduction)
latency: 5.518ms -> 2.591ms  (2.13x)
```

Experiments that touch a real pretrained model (`01`, `02`, `03`, `06`) have
a `--smoke` flag that runs the full pipeline on synthetic data /
randomly-initialized models in seconds, with no downloads — useful for
verifying the machinery before spending GPU time on the real run. The rest
(`00`, `04`, `05`, `07`) are synthetic already and run in seconds as-is. CI
runs all of them this way on every commit (see `.github/workflows/tests.yml`).

## API

```python
from prunelib import compute_score, keep_indices, prune_conv_bn, prune_ffn_block

scores = compute_score(conv.weight, method="max_k", k=3)   # or "l1", "l2", "random"
keep_idx = keep_indices(scores, n_to_prune)                 # complement of select_prune_indices(scores, n_to_prune)
new_conv, new_bn, new_next_conv = prune_conv_bn(conv, keep_idx, bn=bn, next_conv=next_conv)
```

For Transformer FFN blocks:

```python
from prunelib import prune_ffn_block
new_fc1, new_fc2 = prune_ffn_block(fc1, fc2, keep_idx)
```

`compute_score` also takes a Linear weight `[out_features, in_features]`
directly (no reshaping to a fake conv tensor needed) — e.g. `compute_score(
fc1.weight, method="max_k", k=3)`.

For attention heads:

```python
from prunelib import prune_attention_heads
new_q, new_k, new_v, new_out = prune_attention_heads(
    query, key, value, output, keep_heads=keep_heads, num_heads=num_heads,
)
```

For redundancy scanning (channels, attention heads, or arbitrary activation
patterns):

```python
from prunelib import pairwise_distance_matrix, CoActivationScanner
dist = pairwise_distance_matrix(vectors, metric="manhattan")  # or "euclidean", "cosine"
scanner = CoActivationScanner(firing_rate_ceiling=0.9)
similarity = scanner.jaccard(activation_mask)
```

Everything above needs the caller to already know the seam (`next_conv=`,
which two Linears form an FFN block). `prunelib.graph.DependencyGraph`
doesn't — it traces an arbitrary model with `torch.fx` and works out which
other layers a prune decision couples to (a residual/skip partner, a
squeeze-and-excitation gate, a downstream conv/Linear, a `cat`, a flatten
into a classifier head) on its own, whether activations are written as
modules (`nn.ReLU()`) or functions (`F.relu(x)`):

```python
from prunelib import DependencyGraph

dep = DependencyGraph(model, example_input)          # one graph, reused for as many prunes as you like
group = dep.get_pruning_group(model.layer2[0].conv2, keep_idx)
group.prune()                                         # mutates model in place -- see group.py's docstring for why
```

It handles Conv2d/BatchNorm/Linear chains coupled by elementwise add,
`torch.cat`, the conv-output-flattened-into-Linear boundary, and depthwise
convs — see `prunelib/graph.py`'s module docstring for exactly what it does
and doesn't handle (it does not attempt *automatic* attention-block
discovery; a `special_handlers` hook lets you register one manually, see
below).

`prune_model` is the one-call convenience on top of `DependencyGraph` —
score, select, and prune a layer plus everything it's coupled to, for any
model the graph can trace (not just VGG's flat `.features`):

```python
from prunelib import prune_model

group = prune_model(model, example_input, model.layer2[0].conv2, prune_fraction=0.3, method="l1")
```

`DependencyGraph` also has a two-phase mode, mirroring the mask-then-compress
workflow below at the level of a whole dependency group instead of one layer:

```python
group = dep.get_pruning_group(layer, keep_idx)
group.mask()                 # zero the group's channels, shapes unchanged -- safe to fine-tune against
# ... fine-tune / evaluate ...
group.commit_and_compress()  # bake the zeros in and physically shrink everything the group touches
```

And for attention blocks specifically -- which `DependencyGraph` can't wire
up on its own, since `prune_attention_heads` needs four Linears rewired
together at once, not one module resized -- `special_handlers` registers a
handler that takes over when a given block type is the *starting* layer of
a `get_pruning_group` call:

```python
from prunelib import DependencyGraph, LeafTracer

def handle_attention_block(block, keep_heads):
    block.query, block.key, block.value, block.out = prune_attention_heads(
        block.query, block.key, block.value, block.out,
        keep_heads=keep_heads, num_heads=block.num_heads,
    )
    block.num_heads = keep_heads.numel()
    return block

dep = DependencyGraph(
    model, example_input,
    tracer=LeafTracer([MyAttentionBlockClass]),  # needed so the block traces as one node
    special_handlers={MyAttentionBlockClass: handle_attention_block},
)
dep.get_pruning_group(model.attn, keep_heads).prune()
```

### Extending `prunelib` without editing it

Every pluggable part — saliency scorers, selection rules, distance metrics,
quantization methods, the layer types `DependencyGraph` can prune, and the
ops it can carry a prune through — is a public registry. Register from your own code, and every entry point that
dispatches on it picks the new entry up:

```python
from prunelib import (
    ChannelRole, DistanceMetric, ModuleRule, propagate_elementwise, register_distance_metric,
    register_module_rule, register_op_propagator, register_quantization_method,
    register_saliency_method,
)

@register_saliency_method("taylor")            # now valid as method="taylor" in compute_score,
def taylor_saliency(weight, **kwargs): ...     # select_prune_indices_by_method, prune_model, vgg.py

register_distance_metric("chebyshev", DistanceMetric(  # scanning and K-Means both accept it
    pairwise=lambda x, y: torch.cdist(x, y, p=float("inf")),
    centroid=lambda m: (m.max(0).values + m.min(0).values) / 2,
))

register_quantization_method("log2", my_log2_round_trip)   # quantize_model_(model, method="log2")

class Conv1dRule(ModuleRule):                  # teach DependencyGraph a new layer type
    def role(self, conv): return ChannelRole.MIXING
    def rebuild(self, conv, prune_out, prune_in): ...
    # optional, for a type whose output channels aren't dim 0 of its weight (ConvTranspose2d):
    # output_weight(self, conv) -> weight as [out, in, ...]; mask(self, conv, prune_out); commit_mask(self, conv)
    # optional, for a type whose tensors keep channels last rather than on dim 1 (as Linear's do):
    # channel_dim(self, module) -> -1
register_module_rule(nn.Conv1d, Conv1dRule())  # or DependencyGraph(..., module_rules={...}) for one graph
                                               # prune_model then scores and prunes Conv1d too

register_op_propagator(torch.maximum, propagate_elementwise)  # a residual merged with torch.maximum couples like `+`
                                                              # (or DependencyGraph(..., op_propagators={...}));
                                                              # propagate_channelwise for your own activation function
```

Every `method=` argument also takes the implementation itself, for a
one-off not worth registering: a selector `(weight, prune_amount) ->
prune_idx` for `prune_model` / `prune_vgg_layer` / `mask_vgg_layer`, a
scorer for `compute_score`, a same-shape round-trip for `quantize_model_`.
Whatever answers is held to its contract -- one score per output channel,
exactly `prune_amount` distinct channels, the parameter's own shape -- and
a plugin that breaks it raises, naming itself. Every pruned module is rebuilt by
`surgery.py`'s `slice_conv2d` / `slice_depthwise_conv2d` / `slice_linear` /
`slice_batchnorm`, each of which returns a copy of the original with only
its channels resized: same class (a `Conv2d` subclass stays that
subclass), configuration, device, dtype, train/eval mode and
`requires_grad`. `tests/test_extension_points.py` has a worked example of
each extension point.

## Transformer techniques (`prunelib.transformer`)

Merged from `transformer_pruning`. Where the core API above is stateless
tensor-in/tensor-out, this subpackage works on a whole model (any
HuggingFace BERT/RoBERTa-layout encoder or task model, via
`resolve_adapter`), and adds the pieces weight-only criteria can't see:

| Area | What it adds |
|---|---|
| **Calibration** | `FFNCalibrator` (per-neuron activation moments), `HeadCalibrator` (per-head contribution moments + Michel et al. 2019 gradient importance), `ActivationRecorder` (per-token firing patterns). Padding is masked out everywhere. |
| **FFN criteria** | `SaliencySelector` (any scorer: `TopKMagnitudeScorer`/Max-3, `LpNormScorer`, `CSDScorer`, or any core method via `RegisteredScorer`), `InOutNormSelector`, `ActivationAwareSelector`, `TwinRedundancySelector` (co-activation twins), `WeightClusterRedundancySelector` (K-means on `W_in` direction) |
| **Head criteria** | `RedundantHeadSelector` (OV-circuit or query cosine), `OVNormHeadSelector`, `ActivationAwareHeadSelector`, `GradientHeadSelector` |
| **Cheaper cuts** | Bias compensation (fold a removed neuron's/head's mean output into the bias: zero-ablation becomes mean-ablation) and merging (fold a redundant neuron's output column into its twin) |
| **Model-wide budgets** | `allocation="uniform"` (every layer loses the same fraction) or `"global"` (every unit ranked against every other, with per-layer floors), or your own `AllocationStrategy` |

```python
from prunelib.transformer import (
    ActivationAwareSelector, FFNCalibrator, GradientHeadSelector, HeadCalibrator,
    prune_model_attention, prune_model_ffn,
)

# Heads first: the head cut changes every downstream FFN's input distribution.
cal = HeadCalibrator(model)
prune_model_attention(
    model, GradientHeadSelector(prune_percent=25), allocation="global", normalize="l2",
    stats_by_layer=cal.collect_many(batches),
    gradient_importance_by_layer=cal.collect_gradient_importance(labelled_batches),
    compensate_bias=True,
)
# Then calibrate the FFN on the head-pruned model and cut it.
prune_model_ffn(
    model, ActivationAwareSelector(prune_percent=40), allocation="global",
    stats_by_layer=FFNCalibrator(model).collect_many(batches), compensate_bias=True,
)
```

`python experiments/08_transformer_techniques.py --smoke` runs exactly this
(plus a twin merge) on a random-init HF BERT in seconds.

**Shared with core:** CSD is one implementation (`prunelib.compute_score(w,
"csd")` and `CSDScorer` are the same function, so CSD now works for CNN
channel masking too), and head distances use the core
`pairwise_distance_matrix` registry. The dependency runs one way only:
`prunelib.transformer` imports core, never the reverse
(`tests/transformer/test_package_layout.py` enforces it, along with the
subpackage layering).

Two things share a name across the two layers on purpose. The core
`prunelib.prune_attention_heads(q, k, v, o, keep_heads, num_heads)` is the
tensor-level primitive and takes heads to **keep**. The model-level
`prunelib.transformer.prune_attention_heads(model, layer, head_indices)`
takes heads to **drop** and also updates the layer's head-count
bookkeeping. Likewise, core `"max_k"` treats a Linear weight as a 1x1 conv,
so on an FFN it equals L1, while `TopKMagnitudeScorer(k)` sums each
neuron's k strongest incoming connections.

The research numbers for these criteria have **not** been produced yet.
The harness that produces them is `experiments/research/`: GLUE tasks ×
seeds × criteria × budgets, resumable on free Kaggle/Colab GPUs, with
paired mean ± std tables and plots. See
[`docs/RUNNING_EXPERIMENTS.md`](docs/RUNNING_EXPERIMENTS.md) and
`notebooks/pruning_study_kaggle_colab.ipynb`.

## Results

CNN results below are the published, peer-reviewed figures (see
`PUBLICATIONS.md`). Latency is a fresh measurement from `experiments/00_demo.py`
on this package's implementation — **run it on your own machine before citing
a specific multiplier**; wall-clock speedup depends on hardware, batch size,
and how much of the network is pruned, and will not be identical across runs.

| Method | Model | Params ↓ | FLOPs ↓ | Acc. drop | Venue |
|---|---|---|---|---|---|
| Max-3 saliency | VGG16 / CIFAR-10 | 46.1% | 61.9% | <1% | IEEE Access 2024 |
| Max-3 saliency | ResNet56 | 35.2% | 35.2% | <1% | IEEE Access 2024 |
| CSD group regularization | VGG16 | 46.1% | 61.9% | 0.95% | IEEE Access 2024 |
| Manhattan K-Means | VGG16 | 35.2% | 49.1% | 0.98% | IEEE Access 2024 |
| Hybrid ordering (channel→channel→kernel) | VGG16 / Intel IC | 58.4% | 42.8% | 4.4% | IEEE ICCCNT 2023 |

| Component | Status |
|---|---|
| `saliency.py` — Max-k/L1/L2/random, Conv2d and Linear weights | Unit-tested, 10/10 passing |
| `surgery.py` — Conv/BN/FFN/attention-head structural surgery | Unit-tested, verified against a real HF BERT forward pass |
| `masking.py` / `vgg.py` — two-phase mask-then-compress | Unit-tested, including a whole-VGG16 mask → compress run |
| CUDA — every pruning path on a GPU | Both CUDA tests pass and the full suite passes on a GTX 1650 (2026-10-13); every experiment's `--device cuda` output matches its CPU run |
| `graph.py` / `group.py` / `op_rules.py` / `oneshot.py` — `torch.fx`-traced dependency resolution (elementwise merges incl. squeeze-and-excitation, functional activations, cat/flatten/depthwise), two-phase `PruningGroup`, `special_handlers`, `prune_model` | Unit-tested; `experiments/06 --tiny-check` verified against a real `torchvision.models.resnet18`, including cascading through a whole residual stage; torchvision MobileNetV3-Small pruned through its squeeze-and-excitation blocks (`test_graph.py`) |
| `quantization.py` — Float16/INT8/Fixed-Point32 post-training quantization | Unit-tested, including a brute-force formula check for INT8 and a clipping-not-wrapping check for Fixed-Point32; `experiments/07` runs the full pipeline on synthetic data, not yet against a real fine-tuned model |
| `scanners.py` — distance metrics + co-activation | Unit-tested |
| `registry.py` / `selection.py` / `distance.py` / `module_rules.py` — public extension points (scorers, selection rules, metrics, quantization methods, prunable layer types, graph ops) | Unit-tested, including a custom Conv1d rule and a `torch.maximum` residual driving `DependencyGraph` end to end; refactor verified bit-identical against the previous implementation on every pruning path |
| `clustering.py` — K-Means (Manhattan/Euclidean/Cosine) selection, prune lowest-L1 within each cluster | Unit-tested, including a brute-force check of the selection rule and end-to-end through `prune_model` and both VGG paths; paper's accuracy numbers not yet reproduced here |
| `experiments/01` VGG-CIFAR10 sweep | `--tiny-check` runs the real `torchvision.models.vgg16` class through real `prune_vgg_layer`/`prune_conv_bn` calls end to end (verified, ~3-4 min on CPU); full run (real CIFAR-10 + ImageNet weights) not yet executed |
| `experiments/02` BERT FFN sweep | Pipeline verified in `--smoke` against real `transformers` model classes; full run not yet executed |
| `experiments/03` head redundancy | Distance scan plus K-Means head pruning (`prune_attention_heads`) verified in `--smoke` against a real HF BERT forward pass; full run needs a fine-tuned checkpoint |
| `experiments/05` ordering | Scoring-perturbation mechanism verified; full accuracy-drop reproduction not yet run |

That last column is deliberately explicit: the CNN numbers above are the
published, real results. The Transformer-extension experiments are new
infrastructure — correct and tested, but not yet run against real fine-tuned
models. Don't claim results those runs haven't produced yet.

## Two-phase pruning: mask, then compress

The original design intent behind the old driver scripts (confirmed
directly, not inferred) was: mask the weights being pruned during the
schedule, and once it's done, build a compressed model by copying the
unmasked (surviving) weights across. `prunelib.masking` implements exactly
that, using `torch.nn.utils.prune.custom_from_mask` instead of the
hand-rolled `BasePruningMethod` subclasses that caused the original bugs
(see `GITHUB_AUDIT.md` section 11 and `LEGACY_PIPELINE_MIGRATION.md`):

```python
from prunelib import mask_channels, commit_mask, compress_masked_conv_bn, select_prune_indices, compute_score

# Phase 1, safe to call repeatedly across a fine-tuning schedule:
scores = compute_score(conv.weight, method="max_k", k=3)
mask_channels(conv, select_prune_indices(scores, n_to_prune))
# ... fine-tune / evaluate with the mask active as many times as you like ...

# Phase 2, once, when you're ready to commit:
commit_mask(conv)
new_conv, new_bn, new_next_conv, keep_idx = compress_masked_conv_bn(conv, bn=bn, next_conv=next_conv)
```

For a whole VGG16, `archive/legacy_pipeline` wraps this into a complete
pipeline — see `LEGACY_PIPELINE_MIGRATION.md` for how to run it and exactly
what it replaces.

## Quantization

`prunelib.quantization` implements the three post-training quantization
methods from the thesis this repo is based on (Ch. 6.6) as a separate
compression stage, applied *after* pruning:

```python
from prunelib import quantize_model_, quantize_int8_linear, dequantize_int8_linear, estimate_size_bytes

# Float16 or Fixed-Point32: in-place, round-trips every floating-point
# parameter through the target precision, cast back to float32
# (module_types=prunelib.quantization.QUANTIZABLE_MODULE_TYPES for the thesis's Linear/Conv2d/BatchNorm scope).
quantize_model_(pruned_model, method="float16")
quantize_model_(pruned_model, method="fixed_point32", integer_bits=3, fractional_bits=28)

# Linear INT8: per-tensor scale/zero-point, since realizing its actual
# memory savings means storing int8 values plus that metadata, not a
# same-shape float tensor you can substitute in place.
q = quantize_int8_linear(conv.weight)
approx_weight = dequantize_int8_linear(q)

estimate_size_bytes(pruned_model, bits_per_param=16)  # compare precision options without writing a checkpoint per option
```

See `experiments/07_quantization.py` for the whole pipeline (`prune_model`
then all three methods) end to end, and `KT.md` section 10.2 for the
thesis's own numbers (Float16: 1.34% accuracy drop for half the memory;
Fixed-Point32: 3.26%, markedly worse, since a fixed exponent can't adapt to
a layer's actual weight distribution) — not yet reproduced against a real
fine-tuned model in this codebase, only verified mechanically so far.

## Repository layout

```
prunelib/
    registry.py   name -> implementation registries, the shared extension mechanism
    saliency.py   Max-k (correct), L1, L2, CSD, random -- any [out, in, *kernel] weight
    selection.py  weight + budget -> indices to prune, by any registered rule
    clustering.py K-Means channel selection: prune lowest-L1 within each cluster
    distance.py   Manhattan/Euclidean/Cosine metrics (+ matching K-Means centroids)
    indices.py    index-set helpers: complement, expand channel -> block of columns;
                  index sets live on the CPU, moved to the data's device to index it
    surgery.py    slice_* primitives; conv/BN/FFN/attention-head structural surgery;
                  live_tensor (a masked weight as of now, not of the last forward pass)
    masking.py    two-phase mask-then-compress workflow (torch.nn.utils.prune)
    module_rules.py  per-layer-type rules DependencyGraph prunes through (Conv2d,
                  Linear, every BatchNorm/InstanceNorm built in; register more)
    op_rules.py   how a prune passes through + - * /, functional activations,
                  cat, flatten (register more ops)
    graph.py      torch.fx dependency resolution: the trace (one or several inputs)
                  and get_pruning_group; special_handlers/LeafTracer (attention-block hook)
    propagation.py  one prune decision's walk: which layers it touches
                  (merges/cat/flatten/depthwise), on whichever dim holds the channels
    group.py      PruningGroup: applies that decision -- .prune(), or
                  .mask() then .commit_and_compress(); refuses once the model has changed
    oneshot.py    prune_model(): score, select and prune any traceable model in one call
    quantization.py  Float16 / linear INT8 / Fixed-Point32 post-training quantization
    vgg.py        VGG wiring: build_vgg16, mask_vgg_layer, compress_masked_vgg
    scanners.py   pairwise distance matrix + co-activation scanning
    evaluate.py   parameter counts, measured latency, estimated size at a bit-width
    transformer/  model-level Transformer pruning (merged from transformer_pruning),
                  layered lowest-first; each layer imports only those above it:
        models/       adapters (BERT/RoBERTa layout, resolve_adapter), layer discovery
        measurement/  hooks, FFN/head calibration, activation recording
        analysis/     scorers, network scanner, OV-circuit math, twins, k-means
        selection/    contexts, budgets, FFN and head selectors
        surgery/      FFNSurgeon (merge + bias compensation), AttentionSurgeon
        pipeline/     allocation strategies, prune_* entry points
experiments/
    00_demo.py                  runs in seconds
    01_vgg_cifar10_sweep.py     Max3 vs L1 vs L2 vs random
    02_bert_sst2_sweep.py       FFN pruning on BERT
    03_head_redundancy.py       head similarity across layers
    04_coactivation.py          activation-based redundancy
    05_ordering.py              does the CNN ordering result transfer?
    06_generic_pruning.py       DependencyGraph on a real ResNet-18, no seam passed by hand
    07_quantization.py          prune_model() + all three quantization methods, one pipeline
    08_transformer_techniques.py  calibrated head + FFN pruning, twin merging
    research/                   the GLUE pruning study (run_study.py, summarize.py,
                                variants.py, glue.py) -- see docs/RUNNING_EXPERIMENTS.md
notebooks/
    run_on_colab_kaggle.ipynb          CNN pipeline (tests, VGG prune/fine-tune) on Colab/Kaggle
    pruning_study_kaggle_colab.ipynb   the GLUE transformer study on Kaggle/Colab
docs/
    RUNNING_EXPERIMENTS.md      step-by-step guide to producing publishable numbers
archive/
    legacy_pipeline/            corrected replacement for the six original
        config.py, data.py, model.py,   driver scripts -- now redundant with
        train.py, pipeline.py           pruning_framwork_v4, see
                                         LEGACY_PIPELINE_MIGRATION.md
tests/          191 core tests, each naming the defect or behavior it guards against
    transformer/  364 tests for prunelib.transformer (BERT- and Llama-shaped stub models, no download)
```

## Citation

See `CITATION.cff`, or `PUBLICATIONS.md` for full BibTeX entries for all six
papers this code implements or extends.

## License

MIT — see `LICENSE`.
