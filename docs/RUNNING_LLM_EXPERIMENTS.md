# Running the LLM pruning experiment on Kaggle / Colab

Notebook: `notebooks/llm_pruning_kaggle_colab.ipynb`. It runs
`experiments/09_llm_prune.py` (unchanged) on free GPUs. The BERT/GLUE study has
its own guide, [RUNNING_EXPERIMENTS.md](RUNNING_EXPERIMENTS.md).

## Question

For decoder-only LLMs pruned in one shot (no fine-tuning), which criterion for
FFN neurons and for attention heads keeps WikiText-2 perplexity lowest at a
given cut?

## Where to run

| | Kaggle (main runs) | Colab free (pilot, spare capacity) |
|---|---|---|
| GPU | T4 x2; the notebook runs one job on each | one T4, not guaranteed |
| Session | up to about 12 h, runs in the background with *Save Version* | limits are not published and vary; keep the tab open |
| Weekly quota | about 30 GPU hours (check your profile) | not published |
| Results persist in | the version's Output; attach it as input to resume | Google Drive |

Check these limits on the platforms before planning around them; they change.
Avoid the P100 if it is still offered: current PyTorch builds may not support it.

## Setup

1. **Kaggle:** *Create → New Notebook → File → Import Notebook*. Set
   *Accelerator* to **GPU T4 x2** and *Internet* **on** (needs a phone-verified
   account).
2. **Colab:** *File → Upload notebook*, then *Runtime → Change runtime type →
   T4 GPU*.

The notebook clones `REF` (default `main`) from GitHub, so only pushed code
runs. No Hugging Face token is needed: every suggested model is ungated.

## Stages

Change `STAGE` in the configuration cell and run all. "Runs" is for one model
with three seeds.

| Stage | What runs | Runs | Go on when |
|---|---|---|---|
| `pilot` | Qwen3-0.6B, 25% FFN cut, `random` / `activation` / `inout`, 16 windows of 512 tokens | 3 | it matches the reference below |
| `ffn` | 5 criteria at 10, 25, 40%; full test split, 2048-token windows | 33 | `activation` or `fluctuation` separate from `random` |
| `heads` | 6 criteria at 25, 50% | 28 | at least one budget is not catastrophic for all |
| `combined` | heads + FFN together, chosen pair vs. random pair | 12 | |
| second model | repeat `ffn` / `heads` with `MODELS` changed | 61 | |

Seed-dependent criteria (random, and those that calibrate on sampled windows)
run once per seed. Weight-only criteria are deterministic and run once.

**Pilot reference** (CPU, from KT.md section 10): dense 34.23; `activation`
48.1; `random` 153.6; `inout` about 1e7. A T4 should agree closely for the
first three. `inout` is in a range where small numerical differences move
perplexity a lot, so only its order of magnitude is meaningful.

**Cost.** Nothing has been timed on a GPU yet. After the first `ffn` results,
section 7 of the notebook prints the measured time per run and the hours left
for each stage. If it does not fit the quota, set `MAX_WINDOWS` (for example
64) for *all* rows of a comparison, or drop the 10% budget.

**Second model.** `Qwen/Qwen3-1.7B` tests the same family at twice the width.
`HuggingFaceTB/SmolLM2-1.7B` is Llama-architecture, without grouped key/value
heads. Qwen3-4B does not fit a T4 in fp32 with this script.

## Resuming

Every finished run is its own file in `llm_runs/runs/`, named from its
settings, so re-running skips it. A failed run leaves a log in `llm_runs/logs/`
and is retried next time. Changing a setting (window length, seeds, rounding)
makes new runs rather than overwriting old ones. Keep `REF` fixed across
sessions; the notebook warns if results come from several commits.

## Before trusting or publishing numbers

- **The LLM path has not been run on CUDA.** The notebook's mechanics cell and
  the pilot are its first test there.
- **One-shot numbers only.** There is no recovery fine-tuning.
- **Head cuts use `granularity="group"`,** which removes whole key/value groups.
  On Qwen3 the step is 12.5%.
- **The percent applies per layer,** to heads and FFN width, not to total
  parameters. Use `params_cut` when comparing across stages. FFN widths are
  rounded to multiples of 64, so plot the realized cut.
- **Seeds vary calibration and random selection only.** The evaluation text is
  fixed, so deterministic criteria have no error bar.
- **Choosing the `combined` pair from the test split is selection on test.**
  Say so in the write-up, or re-choose on the validation split first (needs a
  change to `09_llm_prune.py`).
- **No latency here.** Two jobs on shared cloud GPUs give unreliable timings;
  measure it separately on one fixed machine with `--latency`.
