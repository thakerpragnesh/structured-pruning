"""Abstraction over "how to reach into a transformer model", so pruning
orchestration, attention-head analysis, and activation recording never
need to know a specific model family's attribute layout.

Before this, `prune_ffn_layer`, `AttentionHeadAnalyzer`, and
`ActivationRecorder` each hardcoded `model.encoder.layer[i]...` -- fine
while only BERT existed, but it meant those three modules (high-level
policy) depended directly on one concrete model shape (a low-level
detail) instead of on an abstraction (Dependency Inversion). Supporting
a differently-shaped architecture meant editing all three.

Now they depend on adapter interfaces instead. Those interfaces are
split in two -- `FFNLayerAdapter` (get/set the FFN pair) and
`AttentionLayerAdapter` (get/set the attention quartet, head count) --
because no consumer needs both: `prune_ffn_layer` and `ActivationRecorder`
only touch the FFN side, `AttentionHeadAnalyzer` only touches the
attention side. Keeping them separate means a future adapter for a model
that only needs FFN pruning support implements `FFNLayerAdapter` alone,
instead of being forced to also stub out attention methods it has no use
for (Interface Segregation). Both share `LayerStackAdapter`, the one
place "how many layers, and which ones" is answered.

**Which adapter a consumer gets** is decided in exactly one place,
`resolve_adapter`. Every consumer used to default to
`adapter or BertLayerAdapter(model)` -- nine call sites that each named
the one concrete adapter, so supporting a second model family meant
passing `adapter=` at every call or editing every default. Now consumers
ask `resolve_adapter(model, adapter)`, which consults a registry; a new
family is one `register_adapter(...)` call (Open/Closed) and no consumer
names a concrete adapter (Dependency Inversion).
"""
from abc import ABC, abstractmethod

import torch.nn as nn


class LayerStackAdapter(ABC):
    """What every adapter shares: the model is a stack of numbered layers.

    `num_layers()` is optional -- only whole-model entry points need it --
    so its default explains what to override rather than being abstract.
    It used to be defined twice, once on each sub-interface, with two
    different error messages for the same missing method.
    """

    def num_layers(self) -> int:
        """How many transformer layers the model has."""
        raise NotImplementedError(
            f"{type(self).__name__} does not implement num_layers(), which whole-model "
            "pruning and calibration need to enumerate layers. Either override it or pass "
            "an explicit `layer_indices=` list."
        )

    def resolve_layers(self, layer_indices=None) -> list:
        """`layer_indices` as a list, or every layer when it is `None`.

        The single home of the "None means all layers" convention that
        `prune_model_ffn`, `prune_model_attention` and both calibrators
        share.
        """
        if layer_indices is None:
            return list(range(self.num_layers()))
        return list(layer_indices)


class FFNLayerAdapter(LayerStackAdapter):
    # False for a plain two-matrix FFN (`act(x @ W_in) @ W_out`). A
    # `GatedFFNLayerAdapter` (Llama / Qwen / Mistral SwiGLU blocks) sets
    # this True, and consumers then use `get_gated_ffn` instead of `get_ffn`.
    is_gated = False

    @abstractmethod
    def get_ffn(self, layer_idx: int):
        """Return (intermediate_linear, output_linear) for the layer's FFN block."""

    @abstractmethod
    def set_ffn(self, layer_idx: int, intermediate: nn.Linear, output: nn.Linear) -> None:
        """Install a resized (intermediate, output) pair back onto the model."""

    def get_activation_module(self, layer_idx: int) -> nn.Module:
        """Return the module whose output is the FFN's *post-activation*
        hidden tensor -- i.e. exactly what the output projection consumes.

        Deliberately not abstract. Only `ffn_calibration.FFNCalibrator` and
        `activation_recording.ActivationRecorder` need it, so an adapter
        written purely to enable weight-based pruning shouldn't be forced
        to implement it (same Interface Segregation reasoning that split
        `FFNLayerAdapter` from `AttentionLayerAdapter` in the first
        place). The default explains what to override rather than
        failing obscurely.

        Note this is *not* `get_ffn(...)[0]`: that returns the
        intermediate `nn.Linear`, whose output is pre-activation. For
        sign-based firing detection the two agree (GELU and ReLU are both
        positive exactly where their input is), but for any magnitude
        statistic they differ, which is why calibration hooks here.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not implement get_activation_module(), so it cannot "
            "be used for activation calibration or recording. Override it to return the "
            "module emitting the post-activation FFN hidden state (for BERT: "
            "`model.encoder.layer[i].intermediate`)."
        )

    def get_activation_site(self, layer_idx: int):
        """`(module, pre)`: where to hook to see the FFN's post-activation
        hidden tensor. `pre=False` means the module's *output* is that
        tensor (BERT's `intermediate`); `pre=True` means it is the module's
        *input* (the down projection of a gated FFN, whose hidden state
        `act(gate(x)) * up(x)` is never the output of any module).

        Calibration and recording go through this, not through
        `get_activation_module` directly. The default defers to
        `get_activation_module`, so existing adapters are unchanged.
        """
        return self.get_activation_module(layer_idx), False


class GatedFFNLayerAdapter(FFNLayerAdapter):
    """A gated FFN: `down(act(gate(x)) * up(x))`, the SwiGLU block of Llama,
    Mistral, Qwen and their relatives.

    Neuron `i` of the hidden layer owns row `i` of `gate` and of `up` and
    column `i` of `down`, so a cut must slice all three together
    (`FFNSurgeon.resize_gated`). The plain `get_ffn` / `set_ffn` pair
    cannot describe that, so here they raise instead of silently handing
    back two of the three matrices.
    """

    is_gated = True

    @abstractmethod
    def get_gated_ffn(self, layer_idx: int):
        """Return `(gate_linear, up_linear, down_linear)` for the layer."""

    @abstractmethod
    def set_gated_ffn(self, layer_idx: int, gate: nn.Linear, up: nn.Linear,
                      down: nn.Linear) -> None:
        """Install a resized `(gate, up, down)` triple back onto the model."""

    def get_ffn(self, layer_idx: int):
        raise TypeError(
            f"{type(self).__name__} is a gated FFN (gate/up/down); use get_gated_ffn() "
            "instead of get_ffn()."
        )

    def set_ffn(self, layer_idx: int, intermediate, output) -> None:
        raise TypeError(
            f"{type(self).__name__} is a gated FFN (gate/up/down); use set_gated_ffn() "
            "instead of set_ffn()."
        )


class AttentionLayerAdapter(LayerStackAdapter):
    """Three required members: the head count, and getting / setting the
    `(query, key, value, output)` quartet. Everything a head consumer needs
    derives from those -- which is why `hidden_size` (read by nothing) is no
    longer required, and `get_query_weight` is a default built on
    `get_attention_heads` rather than a fourth thing every adapter must
    write.
    """

    @abstractmethod
    def num_attention_heads(self, layer_idx: int) -> int:
        """How many attention heads layer `layer_idx` currently has.

        Deliberately per-layer rather than a model-wide property:
        `attention_surgery.prune_attention_heads` can remove heads from one
        layer while leaving others untouched, so a single shared number --
        such as `config.num_attention_heads` -- would be wrong for every
        layer but the one just pruned. HuggingFace's own head-count
        bookkeeping lives on the per-layer self-attention module for the
        same reason; see `BertLayerAdapter.set_attention_heads`.
        """

    def num_key_value_heads(self, layer_idx: int) -> int:
        """How many key/value heads layer `layer_idx` has.

        Equal to `num_attention_heads` for multi-head attention (the
        default, so BERT-style adapters need not override it). Smaller for
        grouped-query attention, where each key/value head is shared by
        `num_attention_heads // num_key_value_heads` consecutive query
        heads: query head `h` reads key/value head `h // group_size`.
        """
        return self.num_attention_heads(layer_idx)

    @abstractmethod
    def get_attention_heads(self, layer_idx: int):
        """Return `(query, key, value, output)` Linear modules for the
        layer's multi-head attention block: `query` partitions its output
        rows into per-head blocks, `output` is the attention block's output
        projection, whose input columns partition the same way. `key` and
        `value` partition theirs into key/value-head blocks, which are the
        same blocks as the query's unless the layer uses grouped-query
        attention (`num_key_value_heads`).
        """

    @abstractmethod
    def set_attention_heads(self, layer_idx: int, query: nn.Linear, key: nn.Linear,
                             value: nn.Linear, output: nn.Linear, num_heads: int) -> None:
        """Install a resized `(query, key, value, output)` quartet and
        update the per-layer head-count bookkeeping the model's own forward
        pass relies on to reshape Q/K/V into heads.

        An adapter for a grouped-query model also accepts `num_kv_heads=`
        (the new key/value head count) and must record it. It is passed
        only when the layer's key/value head count differs from its query
        head count, so an adapter that only knows multi-head attention
        keeps working with this exact signature.
        """

    def get_query_weight(self, layer_idx: int):
        """The layer's attention query projection weight."""
        return self.get_attention_heads(layer_idx)[0].weight.data


class TransformerLayerAdapter(FFNLayerAdapter, AttentionLayerAdapter):
    """Convenience union for an adapter that supports both sides, as
    `BertLayerAdapter` does. Consumers should still depend on whichever
    single sub-interface they actually need.
    """


class BertLayerAdapter(TransformerLayerAdapter):
    """Adapter for HuggingFace's `BertModel` layout (`encoder.layer[i]`),
    which RoBERTa's model class also uses.
    """

    def __init__(self, model):
        self.model = model

    @property
    def hidden_size(self) -> int:
        return self.model.config.hidden_size

    def num_attention_heads(self, layer_idx: int) -> int:
        return self.model.encoder.layer[layer_idx].attention.self.num_attention_heads

    def get_ffn(self, layer_idx: int):
        layer = self.model.encoder.layer[layer_idx]
        return layer.intermediate.dense, layer.output.dense

    def set_ffn(self, layer_idx: int, intermediate: nn.Linear, output: nn.Linear) -> None:
        layer = self.model.encoder.layer[layer_idx]
        layer.intermediate.dense = intermediate
        layer.output.dense = output

    def get_activation_module(self, layer_idx: int) -> nn.Module:
        # BertIntermediate == dense + intermediate_act_fn, so its output
        # is post-activation; `layer.intermediate.dense` would not be.
        return self.model.encoder.layer[layer_idx].intermediate

    def num_layers(self) -> int:
        return len(self.model.encoder.layer)

    def get_attention_heads(self, layer_idx: int):
        self_attn = self.model.encoder.layer[layer_idx].attention.self
        output = self.model.encoder.layer[layer_idx].attention.output.dense
        return self_attn.query, self_attn.key, self_attn.value, output

    def set_attention_heads(self, layer_idx: int, query: nn.Linear, key: nn.Linear,
                             value: nn.Linear, output: nn.Linear, num_heads: int) -> None:
        layer = self.model.encoder.layer[layer_idx]
        self_attn = layer.attention.self
        self_attn.query, self_attn.key, self_attn.value = query, key, value
        layer.attention.output.dense = output
        # BertSelfAttention.forward reshapes Q/K/V using these three
        # attributes, not config.num_attention_heads -- HuggingFace's own
        # `prune_heads()` updates them the same way and deliberately leaves
        # config alone (see docs/CHANGELOG.md, "Deferred"). Recomputing
        # attention_head_size from the resized weight rather than trusting
        # the old value catches a caller who passed heads of mismatched size.
        self_attn.num_attention_heads = num_heads
        self_attn.attention_head_size = query.weight.shape[0] // num_heads
        self_attn.all_head_size = num_heads * self_attn.attention_head_size


class DecoderLayerAdapter(GatedFFNLayerAdapter, AttentionLayerAdapter):
    """Adapter for HuggingFace decoder-only models built from
    `model.layers[i].self_attn.{q,k,v,o}_proj` and
    `model.layers[i].mlp.{gate,up,down}_proj`: Llama, Mistral, Qwen2, Qwen3
    and anything else with that naming. Give it the model that owns
    `.layers` (for a `*ForCausalLM`, `resolve_adapter` unwraps to
    `base_model` itself).

    What it knows that BERT's adapter did not:

    - **Grouped-query attention.** Query rows hold `num_heads * head_dim`,
      key/value rows `num_kv_heads * head_dim`, and the two counts are read
      off the projections' own shapes divided by the attention module's
      `head_dim`. `set_attention_heads` also rewrites the module's
      `num_key_value_groups`, the one attribute HuggingFace's forward pass
      (`repeat_kv`) still trusts; everything else is inferred from tensor
      shapes (`view(..., -1, head_dim)`).
    - **A non-square output projection.** `o_proj` takes `num_heads *
      head_dim` inputs, which is not `hidden_size` for some checkpoints
      (e.g. Qwen3-0.6B).
    - **A gated FFN**, via `GatedFFNLayerAdapter`. Calibration hooks the
      *input* of `down_proj`, the only place the post-activation hidden
      state exists.

    `model.config.num_attention_heads` / `num_key_value_heads` are left
    alone, as `BertLayerAdapter` leaves BERT's: they describe one number
    for the whole model, and a pruned model has a different count per
    layer. The pruned model therefore runs, but cannot be reloaded with
    `from_pretrained` from its config alone.
    """

    def __init__(self, model):
        self.model = model

    def _layer(self, layer_idx: int):
        return self.model.layers[layer_idx]

    def _head_dim(self, layer_idx: int) -> int:
        attn = self._layer(layer_idx).self_attn
        head_dim = getattr(attn, "head_dim", None)
        if head_dim is None:
            config = self.model.config
            head_dim = getattr(config, "head_dim", None) or (
                config.hidden_size // config.num_attention_heads
            )
        return head_dim

    def num_layers(self) -> int:
        return len(self.model.layers)

    def num_attention_heads(self, layer_idx: int) -> int:
        return self._layer(layer_idx).self_attn.q_proj.out_features // self._head_dim(layer_idx)

    def num_key_value_heads(self, layer_idx: int) -> int:
        return self._layer(layer_idx).self_attn.k_proj.out_features // self._head_dim(layer_idx)

    def get_attention_heads(self, layer_idx: int):
        attn = self._layer(layer_idx).self_attn
        return attn.q_proj, attn.k_proj, attn.v_proj, attn.o_proj

    def set_attention_heads(self, layer_idx: int, query: nn.Linear, key: nn.Linear,
                            value: nn.Linear, output: nn.Linear, num_heads: int,
                            num_kv_heads: int = None) -> None:
        attn = self._layer(layer_idx).self_attn
        head_dim = self._head_dim(layer_idx)
        num_kv_heads = num_heads if num_kv_heads is None else num_kv_heads
        if query.out_features != num_heads * head_dim:
            raise ValueError(
                f"query projection has {query.out_features} outputs, but {num_heads} heads of "
                f"size {head_dim} need {num_heads * head_dim}. Heads can be removed, but head_dim "
                "cannot change."
            )
        if key.out_features != num_kv_heads * head_dim or value.out_features != key.out_features:
            raise ValueError(
                f"key/value projections have {key.out_features}/{value.out_features} outputs, but "
                f"{num_kv_heads} key/value heads of size {head_dim} need {num_kv_heads * head_dim}."
            )
        if num_heads % num_kv_heads:
            raise ValueError(
                f"{num_heads} query heads cannot share {num_kv_heads} key/value heads evenly."
            )
        attn.q_proj, attn.k_proj, attn.v_proj, attn.o_proj = query, key, value, output
        attn.num_key_value_groups = num_heads // num_kv_heads
        # Older HuggingFace versions also cache the counts on the module.
        for name, count in (("num_heads", num_heads), ("num_attention_heads", num_heads),
                            ("num_key_value_heads", num_kv_heads)):
            if hasattr(attn, name):
                setattr(attn, name, count)

    def get_gated_ffn(self, layer_idx: int):
        mlp = self._layer(layer_idx).mlp
        return mlp.gate_proj, mlp.up_proj, mlp.down_proj

    def set_gated_ffn(self, layer_idx: int, gate: nn.Linear, up: nn.Linear,
                      down: nn.Linear) -> None:
        mlp = self._layer(layer_idx).mlp
        mlp.gate_proj, mlp.up_proj, mlp.down_proj = gate, up, down
        if hasattr(mlp, "intermediate_size"):
            mlp.intermediate_size = gate.out_features

    def get_activation_module(self, layer_idx: int) -> nn.Module:
        raise NotImplementedError(
            "A gated FFN's post-activation hidden state is not the output of any module; "
            "it is the input of `mlp.down_proj`. Use get_activation_site(), which hooks that."
        )

    def get_activation_site(self, layer_idx: int):
        return self._layer(layer_idx).mlp.down_proj, True


class LlamaLayerAdapter(DecoderLayerAdapter):
    """`DecoderLayerAdapter` under the name most people look for. Llama,
    Mistral and Qwen2 share this layout, so nothing here is Llama-specific."""


class Qwen3LayerAdapter(DecoderLayerAdapter):
    """`DecoderLayerAdapter` for Qwen3, whose attention adds an RMSNorm on
    each query and key head (`q_norm`, `k_norm`).

    Those norms have `head_dim` weights, shared by every head of the layer.
    Removing whole heads therefore leaves them untouched, and this adapter
    checks that: if a norm's size is not `head_dim`, the layer is not laid
    out the way head removal assumes, and it refuses rather than prune
    silently wrong. (Pruning *inside* a head would have to slice them, and
    also keep RoPE's rotated pairs together; that is not supported.)
    """

    def set_attention_heads(self, layer_idx: int, query, key, value, output, num_heads: int,
                            num_kv_heads: int = None) -> None:
        attn = self._layer(layer_idx).self_attn
        head_dim = self._head_dim(layer_idx)
        for name in ("q_norm", "k_norm"):
            norm = getattr(attn, name, None)
            if norm is not None and norm.weight.shape[-1] != head_dim:
                raise ValueError(
                    f"{name} has {norm.weight.shape[-1]} weights but head_dim is {head_dim}; "
                    "removing whole heads is only valid when the norm is per-head-dim."
                )
        super().set_attention_heads(layer_idx, query, key, value, output, num_heads, num_kv_heads)


def _has_decoder_layout(model) -> bool:
    layers = getattr(model, "layers", None)
    if layers is None or not hasattr(layers, "__len__") or len(layers) == 0:
        return False
    layer = layers[0]
    attn, mlp = getattr(layer, "self_attn", None), getattr(layer, "mlp", None)
    return (
        attn is not None and mlp is not None
        and all(hasattr(attn, n) for n in ("q_proj", "k_proj", "v_proj", "o_proj"))
        and all(hasattr(mlp, n) for n in ("gate_proj", "up_proj", "down_proj"))
    )


def _decoder_adapter_for(model):
    attn = model.layers[0].self_attn
    if hasattr(attn, "q_norm") and hasattr(attn, "k_norm"):
        return Qwen3LayerAdapter(model)
    return LlamaLayerAdapter(model)


def _has_bert_layout(model) -> bool:
    encoder = getattr(model, "encoder", None)
    return encoder is not None and hasattr(encoder, "layer")


# (matches(model) -> bool, factory(model) -> adapter), consulted in order.
_ADAPTER_REGISTRY = [(_has_decoder_layout, _decoder_adapter_for),
                     (_has_bert_layout, BertLayerAdapter)]


def register_adapter(matches, factory):
    """Teach `resolve_adapter` a new model family. Returns a function that
    undoes the registration.

    `matches(model) -> bool` recognises the family's layout; `factory(model)`
    builds its adapter. Registrations are consulted newest first, so a
    caller can also override how an already-supported family is adapted.
    """
    entry = (matches, factory)
    _ADAPTER_REGISTRY.insert(0, entry)

    def unregister():
        if entry in _ADAPTER_REGISTRY:
            _ADAPTER_REGISTRY.remove(entry)

    return unregister


def resolve_adapter(model, adapter=None):
    """The adapter a consumer should use for `model`: `adapter` itself if
    given, otherwise the first registered family that recognises `model` --
    or, failing that, its HuggingFace `base_model`.

    The `base_model` step is what lets a task model be passed directly.
    `BertForSequenceClassification` has no `encoder` of its own, but its
    `base_model` (the `BertModel` inside) does. So the adapter targets the
    encoder's layers while any batches still run through the whole task
    model, loss and all. A bare encoder's `base_model` is itself.
    """
    if adapter is not None:
        return adapter
    candidates = [model]
    base = getattr(model, "base_model", None)
    if base is not None and base is not model:
        candidates.append(base)
    for candidate in candidates:
        for matches, factory in _ADAPTER_REGISTRY:
            if matches(candidate):
                return factory(candidate)
    raise TypeError(
        f"No layer adapter is registered for {type(model).__name__}. Pass `adapter=` "
        "explicitly, or call `adapters.register_adapter(matches, factory)` once to "
        "teach every consumer this model family."
    )
