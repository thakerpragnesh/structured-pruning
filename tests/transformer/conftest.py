"""A minimal BERT-shaped stub model.

The package's adapters target HuggingFace's `encoder.layer[i]` layout,
but nothing in `prunelib.transformer` needs HuggingFace itself -- only a
module tree with that shape. Building the tree by hand keeps the suite
fast, offline, and free of a `transformers`/`datasets` dependency, and
makes it trivial to construct pathological cases (dead neurons, exact
twins, fp16 weights) that a real checkpoint would never hand us.
"""
import pytest
import torch
import torch.nn as nn


class StubConfig:
    def __init__(self, hidden_size, num_attention_heads, intermediate_size):
        self.hidden_size = hidden_size
        self.num_attention_heads = num_attention_heads
        self.intermediate_size = intermediate_size


class StubIntermediate(nn.Module):
    """Mirrors `BertIntermediate`: dense, then the activation."""

    def __init__(self, hidden, intermediate, bias=True):
        super().__init__()
        self.dense = nn.Linear(hidden, intermediate, bias=bias)
        self.intermediate_act_fn = nn.GELU()

    def forward(self, x):
        return self.intermediate_act_fn(self.dense(x))


class StubFFNOutput(nn.Module):
    def __init__(self, intermediate, hidden, bias=True):
        super().__init__()
        self.dense = nn.Linear(intermediate, hidden, bias=bias)

    def forward(self, x):
        return self.dense(x)


class StubSelfAttention(nn.Module):
    """Mirrors `BertSelfAttention`, including its own `num_attention_heads`
    / `attention_head_size` / `all_head_size` -- attributes the *module*
    tracks separately from `config.num_attention_heads`, and the ones
    `attention_surgery.AttentionSurgeon` must update after removing heads.
    """

    def __init__(self, hidden, num_attention_heads):
        super().__init__()
        self.query = nn.Linear(hidden, hidden)
        self.key = nn.Linear(hidden, hidden)
        self.value = nn.Linear(hidden, hidden)
        self.num_attention_heads = num_attention_heads
        self.attention_head_size = hidden // num_attention_heads
        self.all_head_size = self.num_attention_heads * self.attention_head_size

    def _split_heads(self, x):
        return x.view(*x.shape[:-1], self.num_attention_heads, self.attention_head_size).permute(
            0, 2, 1, 3
        )

    def forward(self, x):
        q = self._split_heads(self.query(x))
        k = self._split_heads(self.key(x))
        v = self._split_heads(self.value(x))
        scores = torch.matmul(q, k.transpose(-1, -2)) / (self.attention_head_size ** 0.5)
        context = torch.matmul(torch.softmax(scores, dim=-1), v)
        return context.permute(0, 2, 1, 3).reshape(*x.shape[:-1], self.all_head_size)


class StubSelfOutput(nn.Module):
    """Mirrors `BertSelfOutput`: the attention block's output projection
    plus the residual add, which is why `attention_surgery` must shrink
    only its *input* columns -- its output width (and thus the residual
    it lands on) is the model's hidden size, unaffected by head count.
    """

    def __init__(self, hidden):
        super().__init__()
        self.dense = nn.Linear(hidden, hidden)

    def forward(self, x, residual):
        return self.dense(x) + residual


class StubAttention(nn.Module):
    def __init__(self, hidden, num_attention_heads):
        super().__init__()
        # Attribute is literally named `self` in HuggingFace's layout.
        setattr(self, "self", StubSelfAttention(hidden, num_attention_heads))
        self.output = StubSelfOutput(hidden)

    def forward(self, x):
        return self.output(getattr(self, "self")(x), x)


class StubLayer(nn.Module):
    def __init__(self, hidden, intermediate, num_attention_heads, bias=True):
        super().__init__()
        self.attention = StubAttention(hidden, num_attention_heads)
        self.intermediate = StubIntermediate(hidden, intermediate, bias=bias)
        self.output = StubFFNOutput(intermediate, hidden, bias=bias)

    def forward(self, x):
        x = self.attention(x)
        return self.output(self.intermediate(x)) + x


class StubEncoder(nn.Module):
    def __init__(self, num_layers, hidden, intermediate, num_attention_heads, bias=True):
        super().__init__()
        self.layer = nn.ModuleList(
            StubLayer(hidden, intermediate, num_attention_heads, bias=bias)
            for _ in range(num_layers)
        )


class StubBert(nn.Module):
    def __init__(self, vocab=40, hidden=8, intermediate=16, num_layers=3, heads=2, bias=True):
        super().__init__()
        self.config = StubConfig(hidden, heads, intermediate)
        self.embeddings = nn.Embedding(vocab, hidden)
        self.encoder = StubEncoder(num_layers, hidden, intermediate, heads, bias=bias)

    @property
    def device(self):
        return next(self.parameters()).device

    def forward(self, input_ids, attention_mask=None, **_):
        x = self.embeddings(input_ids)
        for layer in self.encoder.layer:
            x = layer(x)
        return x


@pytest.fixture(autouse=True)
def deterministic():
    torch.manual_seed(1234)


@pytest.fixture
def model():
    return StubBert()


@pytest.fixture
def batches():
    """Two batches with genuine padding, so masking is actually exercised."""
    return [
        {
            "input_ids": torch.tensor([[3, 4, 5, 0], [6, 7, 0, 0]]),
            "attention_mask": torch.tensor([[1, 1, 1, 0], [1, 1, 0, 0]]),
        },
        {
            "input_ids": torch.tensor([[8, 9, 10, 11]]),
            "attention_mask": torch.tensor([[1, 1, 1, 1]]),
        },
    ]


# ---------------------------------------------------------------------------
# A Llama/Qwen-shaped decoder stub: grouped-query attention + a SwiGLU FFN.
#
# Layout and attribute names follow HuggingFace's Llama/Qwen3
# (`layers[i].self_attn.{q,k,v,o}_proj`, `layers[i].mlp.{gate,up,down}_proj`,
# `self_attn.head_dim`, `self_attn.num_key_value_groups`). The attention
# math is real grouped-query attention -- key/value heads are repeated with
# `repeat_interleave` by `num_key_value_groups`, exactly HuggingFace's
# `repeat_kv` -- so a surgery that corrupts the head-to-group mapping
# changes the output, and the tests can compare against zero-ablation.
#
# The defaults are chosen so nothing is square by accident: hidden 16, but
# 8 query heads of size 4 = 32 query features, and 2 key/value heads = 8.
# ---------------------------------------------------------------------------
class StubGQAAttention(nn.Module):
    def __init__(self, hidden, num_heads, num_kv_heads, head_dim, qk_norm=False, o_bias=False):
        super().__init__()
        self.head_dim = head_dim
        self.num_key_value_groups = num_heads // num_kv_heads
        self.q_proj = nn.Linear(hidden, num_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(hidden, num_kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(hidden, num_kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(num_heads * head_dim, hidden, bias=o_bias)
        if qk_norm:  # Qwen3: an RMS-style norm over head_dim, shared by every head
            self.q_norm = nn.LayerNorm(head_dim)
            self.k_norm = nn.LayerNorm(head_dim)

    def forward(self, x):
        batch, seq = x.shape[:2]
        shape = (batch, seq, -1, self.head_dim)  # head count inferred, as HuggingFace does
        q = self.q_proj(x).view(shape)
        k = self.k_proj(x).view(shape)
        v = self.v_proj(x).view(shape)
        if hasattr(self, "q_norm"):
            q, k = self.q_norm(q), self.k_norm(k)
        q, k, v = (t.transpose(1, 2) for t in (q, k, v))
        k = k.repeat_interleave(self.num_key_value_groups, dim=1)
        v = v.repeat_interleave(self.num_key_value_groups, dim=1)
        scores = torch.matmul(q, k.transpose(-1, -2)) / (self.head_dim ** 0.5)
        context = torch.matmul(torch.softmax(scores, dim=-1), v)
        return self.o_proj(context.transpose(1, 2).reshape(batch, seq, -1))


class StubGatedMLP(nn.Module):
    def __init__(self, hidden, intermediate, down_bias=False):
        super().__init__()
        self.gate_proj = nn.Linear(hidden, intermediate, bias=False)
        self.up_proj = nn.Linear(hidden, intermediate, bias=False)
        self.down_proj = nn.Linear(intermediate, hidden, bias=down_bias)
        self.act_fn = nn.SiLU()

    def forward(self, x):
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class StubDecoderLayer(nn.Module):
    def __init__(self, hidden, intermediate, num_heads, num_kv_heads, head_dim, qk_norm, o_bias,
                 down_bias):
        super().__init__()
        self.self_attn = StubGQAAttention(hidden, num_heads, num_kv_heads, head_dim, qk_norm, o_bias)
        self.mlp = StubGatedMLP(hidden, intermediate, down_bias)

    def forward(self, x):
        x = x + self.self_attn(x)
        return x + self.mlp(x)


class StubDecoder(nn.Module):
    """The inner model that owns `.layers` (HuggingFace's `LlamaModel`)."""

    def __init__(self, vocab=40, hidden=16, intermediate=24, num_layers=3, num_heads=8,
                 num_kv_heads=2, head_dim=4, qk_norm=False, o_bias=False, down_bias=False):
        super().__init__()
        self.config = StubConfig(hidden, num_heads, intermediate)
        self.embed_tokens = nn.Embedding(vocab, hidden)
        self.layers = nn.ModuleList(
            StubDecoderLayer(hidden, intermediate, num_heads, num_kv_heads, head_dim, qk_norm,
                             o_bias, down_bias)
            for _ in range(num_layers)
        )

    @property
    def device(self):
        return next(self.parameters()).device

    def forward(self, input_ids, attention_mask=None, **_):
        x = self.embed_tokens(input_ids)
        for layer in self.layers:
            x = layer(x)
        return x


class StubCausalLM(nn.Module):
    """A task wrapper like `LlamaForCausalLM`: no `.layers` of its own, but
    a `base_model` that has them."""

    def __init__(self, **kwargs):
        super().__init__()
        self.model = StubDecoder(**kwargs)

    @property
    def base_model(self):
        return self.model

    @property
    def device(self):
        return self.model.device

    def forward(self, input_ids, attention_mask=None, **kwargs):
        return self.model(input_ids, attention_mask=attention_mask, **kwargs)


@pytest.fixture
def decoder():
    return StubDecoder()


@pytest.fixture
def causal_lm():
    return StubCausalLM()
