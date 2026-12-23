"""
09_llm_prune.py -- prune a decoder-only LLM (Llama / Qwen) and measure what it
cost: perplexity, parameters, optionally latency and a sample generation.

    python experiments/09_llm_prune.py --smoke
    python experiments/09_llm_prune.py --model Qwen/Qwen3-0.6B \\
        --head-method ovnorm --head-percent 25 --ffn-method inout --ffn-percent 25

Steps (all in `prunelib.transformer.prune_llm`): perplexity of the dense model
on the WikiText-2 test split, calibrate, cut heads (grouped-query aware), re-
calibrate, cut FFN neurons, perplexity again. Every criterion is named from
`prunelib.transformer.FFN_BASELINES` / `HEAD_BASELINES`, so a comparison table
is the same command with a different `--ffn-method`.

Tiers (the repo's usual three):

- `--smoke`      random-init tiny Qwen3/Llama, random token stream, no download.
                 CI runs it. Verifies the mechanics, says nothing about quality.
- default        downloads `--model` and WikiText-2 (needs network, `datasets`).
- `--tiny-check` is not provided: the smoke model *is* the real class.

Perplexity convention and caveats: see `prunelib/transformer/measurement/
perplexity.py`. Use the same `--seq-len` and `--max-windows` for every row you
compare, and report them. Calibration windows come from the train split, never
from the split perplexity is measured on. No fine-tuning is done: these are
one-shot, no-recovery numbers.
"""
import argparse
import csv
import datetime
import time
from pathlib import Path

import torch

from prunelib import count_params, measure_latency
from prunelib.transformer import (
    FFN_BASELINES, HEAD_BASELINES, calibration_batches, load_text, perplexity, prune_llm,
    resolve_adapter, tokenize_corpus,
)

FIELDS = [
    "finished_at", "model", "device", "dtype", "head_method", "head_percent", "granularity",
    "head_percent_realized", "ffn_method", "ffn_percent", "ffn_percent_realized",
    "round_to_multiple", "seed", "seq_len", "windows",
    "calib_windows", "dense_ppl", "pruned_ppl", "params_dense", "params_pruned",
    "block_params_dense", "block_params_pruned", "latency_ms_dense", "latency_ms_pruned",
    "seconds",
]


def block_params(model) -> int:
    """Parameters inside the transformer blocks: what pruning can touch.
    (Embeddings and the output head are not, and for a small model they are
    a large share.)"""
    layers = resolve_adapter(model).model.layers
    return sum(p.numel() for layer in layers for p in layer.parameters())


def layout(model):
    """`(total query heads, total FFN neurons)` over all layers: what is left
    after pruning, so a row can say what was *actually* cut, which can differ
    from what was asked for (grouped-query heads move in steps)."""
    adapter = resolve_adapter(model)
    layers = range(adapter.num_layers())
    return (sum(adapter.num_attention_heads(i) for i in layers),
            sum(adapter.get_gated_ffn(i)[0].out_features for i in layers))


def build_smoke_model(seed: int):
    import transformers
    torch.manual_seed(seed)
    common = dict(vocab_size=256, hidden_size=64, intermediate_size=128, num_hidden_layers=3,
                  num_attention_heads=8, num_key_value_heads=2, head_dim=16,
                  max_position_embeddings=256, use_cache=False)
    if hasattr(transformers, "Qwen3Config"):
        model = transformers.Qwen3ForCausalLM(transformers.Qwen3Config(**common))
    else:  # pragma: no cover - older transformers
        model = transformers.LlamaForCausalLM(transformers.LlamaConfig(**common))
    return model.eval()


def load_real(model_id: str, dtype: torch.dtype, device: str):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    try:
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype)
    except TypeError:  # older transformers spell it torch_dtype
        model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype)
    model.config.use_cache = False
    return model.to(device).eval(), tokenizer


def run(args) -> dict:
    started = time.time()
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    dtype = getattr(torch, args.dtype)

    if args.smoke:
        model = build_smoke_model(args.seed).to(device)
        g = torch.Generator().manual_seed(args.seed)
        test_stream = torch.randint(0, 256, (1, 4 * args.seq_len + 7), generator=g)
        train_stream = torch.randint(0, 256, (1, 8 * args.calib_seq_len), generator=g)
        model_name, tokenizer = "smoke-random-qwen3", None
    else:
        model, tokenizer = load_real(args.model, dtype, device)
        print(f"loading WikiText-2 ...")
        test_stream = tokenize_corpus(tokenizer, load_text(split="test"))
        train_stream = tokenize_corpus(tokenizer, load_text(split="train"))
        model_name = args.model

    dense_params, dense_block = count_params(model), block_params(model)
    dense_heads, dense_ffn = layout(model)
    probe = test_stream[:, :min(256, test_stream.shape[1])].to(device)
    dense_latency = measure_latency(model, probe, n_warmup=1, n_iters=3) if args.latency else None

    ppl_args = dict(seq_len=args.seq_len, batch_size=args.batch_size, max_windows=args.max_windows)
    dense = perplexity(model, test_stream, **ppl_args)
    print(f"dense:  ppl {dense.perplexity:9.3f}  ({dense.windows} windows x {dense.seq_len})  "
          f"params {dense_params:,}  blocks {dense_block:,}")

    batches = calibration_batches(train_stream, args.calib_seq_len, args.calib_windows,
                                  seed=args.seed)
    report = prune_llm(
        model, batches, head_method=args.head_method, head_percent=args.head_percent,
        ffn_method=args.ffn_method, ffn_percent=args.ffn_percent, granularity=args.granularity,
        round_to_multiple=args.round_to_multiple, seed=args.seed,
    )
    if report["heads"]:
        print(f"heads per layer:    {list(report['heads'].values())}   "
              f"kv heads: {list(report['kv_heads'].values())}")
    if report["ffn"]:
        print(f"FFN width per layer: {list(report['ffn'].values())}")

    pruned = perplexity(model, test_stream, **ppl_args)
    pruned_params, pruned_block = count_params(model), block_params(model)
    pruned_heads, pruned_ffn = layout(model)
    head_realized = 100 * (1 - pruned_heads / dense_heads)
    ffn_realized = 100 * (1 - pruned_ffn / dense_ffn)
    print(f"realized cut: heads {head_realized:.1f}% (asked {args.head_percent:g}%), "
          f"FFN {ffn_realized:.1f}% (asked {args.ffn_percent:g}%)")
    pruned_latency = measure_latency(model, probe, n_warmup=1, n_iters=3) if args.latency else None
    print(f"pruned: ppl {pruned.perplexity:9.3f}  params {pruned_params:,} "
          f"({100 * (1 - pruned_params / dense_params):.1f}% fewer)  blocks {pruned_block:,} "
          f"({100 * (1 - pruned_block / dense_block):.1f}% fewer)")
    if args.latency:
        print(f"latency (1x{probe.shape[1]}, {device}): {dense_latency:.1f} ms -> {pruned_latency:.1f} ms")

    if args.generate:
        if tokenizer is None:
            prompt = test_stream[:, :8].to(device)
        else:
            prompt = tokenizer(args.generate, return_tensors="pt").input_ids.to(device)
        with torch.no_grad():
            out = model.generate(prompt, max_new_tokens=24, do_sample=False,
                                 pad_token_id=getattr(model.config, "eos_token_id", None) or 0)
        print("generated:", tokenizer.decode(out[0]) if tokenizer else out[0].tolist())

    row = {
        "finished_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "model": model_name, "device": device, "dtype": args.dtype,
        "head_method": args.head_method, "head_percent": args.head_percent,
        "granularity": args.granularity, "head_percent_realized": round(head_realized, 2),
        "ffn_method": args.ffn_method, "ffn_percent": args.ffn_percent,
        "ffn_percent_realized": round(ffn_realized, 2),
        "round_to_multiple": args.round_to_multiple,
        "seed": args.seed, "seq_len": dense.seq_len, "windows": dense.windows,
        "calib_windows": args.calib_windows, "dense_ppl": round(dense.perplexity, 4),
        "pruned_ppl": round(pruned.perplexity, 4), "params_dense": dense_params,
        "params_pruned": pruned_params, "block_params_dense": dense_block,
        "block_params_pruned": pruned_block,
        "latency_ms_dense": None if dense_latency is None else round(dense_latency, 2),
        "latency_ms_pruned": None if pruned_latency is None else round(pruned_latency, 2),
        "seconds": round(time.time() - started, 1),
    }
    if args.out:
        path = Path(args.out)
        path.parent.mkdir(parents=True, exist_ok=True)
        new = not path.exists()
        with path.open("a", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=FIELDS)
            if new:
                writer.writeheader()
            writer.writerow(row)
        print(f"appended a row to {path}")
    return row


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--smoke", action="store_true", help="random-init tiny model, no downloads")
    p.add_argument("--model", default="Qwen/Qwen3-0.6B")
    p.add_argument("--device", default=None, help="default: cuda if available, else cpu")
    p.add_argument("--dtype", default="float32", choices=["float32", "bfloat16", "float16"])
    p.add_argument("--head-method", default="ovnorm", choices=sorted(HEAD_BASELINES))
    p.add_argument("--head-percent", type=float, default=0.0)
    p.add_argument("--granularity", default="within_group", choices=["within_group", "group"])
    p.add_argument("--ffn-method", default="inout", choices=sorted(FFN_BASELINES))
    p.add_argument("--ffn-percent", type=float, default=0.0)
    p.add_argument("--round-to-multiple", type=int, default=1, help="align FFN width (8 or 64)")
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--max-windows", type=int, default=None, help="evaluate only the first N windows")
    p.add_argument("--calib-windows", type=int, default=32)
    p.add_argument("--calib-seq-len", type=int, default=256)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--latency", action="store_true", help="also time a 1x256 forward pass")
    p.add_argument("--generate", default=None, metavar="PROMPT", help="print a greedy sample")
    p.add_argument("--out", default=None, help="append a result row to this CSV")
    return p


if __name__ == "__main__":
    args = parser().parse_args()
    if args.smoke:
        args.seq_len, args.calib_seq_len, args.calib_windows = 32, 32, 4
        args.head_percent = args.head_percent or 50
        args.ffn_percent = args.ffn_percent or 50
        args.generate = args.generate or "smoke"
    elif not (args.head_percent or args.ffn_percent):
        raise SystemExit("nothing to do: give --head-percent and/or --ffn-percent (or --smoke)")
    run(args)
