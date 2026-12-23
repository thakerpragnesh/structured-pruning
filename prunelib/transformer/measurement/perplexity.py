"""Language-model evaluation: perplexity on a token corpus, and the windows
of text a calibration pass needs.

This is the number a pruning paper for LLMs leads with, so the convention
matters and is fixed here:

- The corpus is tokenized as **one stream** (documents joined by a blank
  line) and cut into **non-overlapping windows** of `seq_len` tokens; a
  ragged tail is dropped. This is the WikiText-2 protocol of GPTQ,
  SparseGPT and the structured-pruning papers that follow them, so numbers
  are comparable with theirs when `seq_len` and the tokenizer match.
- Perplexity is `exp(mean negative log-likelihood per predicted token)`,
  where each window predicts `seq_len - 1` tokens (the first has no
  context). Every window has the same size, so this equals the mean of
  per-window losses that those papers report.
- The log-likelihood is accumulated in float32 whatever the model's dtype,
  in sequence slices, because a 150k-token vocabulary at 2048 positions is
  over a gigabyte of float32 logits.

`datasets` is imported lazily (`load_text`), so the rest works without it.
Nothing here is specific to pruning: run it on the dense model first, then
on the pruned one, with the same arguments.
"""
from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F

from .hooks import model_device

WIKITEXT2 = ("Salesforce/wikitext", "wikitext-2-raw-v1")


@dataclass(frozen=True)
class PerplexityResult:
    perplexity: float
    nll: float       # mean negative log-likelihood per predicted token, in nats
    tokens: int      # predicted tokens (seq_len - 1 per window)
    windows: int
    seq_len: int

    def as_dict(self) -> dict:
        return asdict(self)


def load_text(dataset=WIKITEXT2, split: str = "test", column: str = "text",
              separator: str = "\n\n") -> str:
    """One string holding a HuggingFace dataset split, rows joined by
    `separator`. Needs `datasets` and, the first time, network access."""
    try:
        from datasets import load_dataset
    except ImportError as error:
        raise ImportError(
            "load_text needs the `datasets` package (pip install datasets). Alternatively pass "
            "your own text to tokenize_corpus()."
        ) from error
    name, config = dataset
    rows = load_dataset(name, config, split=split)[column]
    return separator.join(rows)


def tokenize_corpus(tokenizer, text: str) -> torch.Tensor:
    """The whole text as one `(1, n_tokens)` LongTensor of ids."""
    ids = tokenizer(text, return_tensors="pt").input_ids
    if ids.dim() != 2 or ids.shape[0] != 1:
        raise ValueError(f"expected one stream of shape (1, n), the tokenizer gave {tuple(ids.shape)}")
    return ids


def _as_stream(token_ids) -> torch.Tensor:
    ids = torch.as_tensor(token_ids, dtype=torch.long)
    if ids.dim() == 2 and ids.shape[0] == 1:
        ids = ids[0]
    if ids.dim() != 1:
        raise ValueError(f"token_ids must be one stream, shape (n,) or (1, n); got {tuple(ids.shape)}")
    return ids


def calibration_batches(token_ids, seq_len: int, n_windows: int, seed: int = 0,
                        batch_size: int = 1) -> list:
    """`n_windows` random windows of `seq_len` tokens as model-ready batches
    (`{"input_ids": (batch, seq_len)}`), for `FFNCalibrator` / `HeadCalibrator`.

    Window start positions are drawn with `seed`, so a calibration set is
    reproducible; draw it from the *training* split, never the one you
    report perplexity on. `labels` is included so the same batches also feed
    `HeadCalibrator.collect_gradient_importance` for a causal LM.
    """
    stream = _as_stream(token_ids)
    if stream.numel() < seq_len:
        raise ValueError(f"corpus has {stream.numel()} tokens, fewer than seq_len={seq_len}")
    generator = torch.Generator().manual_seed(seed)
    starts = torch.randint(0, stream.numel() - seq_len + 1, (n_windows,), generator=generator)
    windows = torch.stack([stream[s:s + seq_len] for s in starts.tolist()])
    return [
        {"input_ids": chunk, "labels": chunk.clone()}
        for chunk in windows.split(batch_size)
    ]


def _window_nll(logits: torch.Tensor, ids: torch.Tensor, chunk: int) -> torch.Tensor:
    """Summed NLL of predicting `ids[:, 1:]` from `logits[:, :-1]`, per row,
    in float32, `chunk` positions at a time."""
    total = torch.zeros(ids.shape[0], dtype=torch.float64, device=logits.device)
    last = ids.shape[1] - 1
    for start in range(0, last, chunk):
        stop = min(start + chunk, last)
        piece = logits[:, start:stop].float()
        target = ids[:, start + 1:stop + 1]
        loss = F.cross_entropy(piece.reshape(-1, piece.shape[-1]), target.reshape(-1),
                               reduction="none").reshape(target.shape)
        total += loss.sum(dim=1).double()
    return total


@torch.no_grad()
def perplexity(model, token_ids, seq_len: int = 2048, batch_size: int = 1,
               max_windows: int = None, loss_chunk: int = 512) -> PerplexityResult:
    """Perplexity of `model` on `token_ids` (a stream, see the module note).

    `model(input_ids=...)` must return something with `.logits` (or a
    `(batch, seq, vocab)` tensor), as every HuggingFace causal LM does.
    `max_windows` evaluates only the first windows, for a quick comparison
    (the dense and pruned model must then use the same value). The model's
    train/eval mode is restored afterwards.
    """
    if seq_len < 2:
        raise ValueError(f"seq_len must be at least 2, got {seq_len}")
    stream = _as_stream(token_ids)
    windows = stream.numel() // seq_len
    if max_windows is not None:
        windows = min(windows, max_windows)
    if windows < 1:
        raise ValueError(
            f"corpus has {stream.numel()} tokens, which is not even one window of seq_len={seq_len}"
        )
    batches = stream[:windows * seq_len].reshape(windows, seq_len)

    device = model_device(model)
    was_training = model.training
    model.eval()
    total_nll = 0.0
    try:
        for batch in batches.split(batch_size):
            ids = batch.to(device)
            out = model(input_ids=ids)
            logits = out if torch.is_tensor(out) else out.logits
            total_nll += _window_nll(logits, ids, loss_chunk).sum().item()
    finally:
        if was_training:
            model.train()

    predicted = windows * (seq_len - 1)
    nll = total_nll / predicted
    return PerplexityResult(
        perplexity=float(torch.exp(torch.tensor(nll, dtype=torch.float64))),
        nll=nll, tokens=predicted, windows=windows, seq_len=seq_len,
    )
