"""Zero-shot task accuracy, delegated to EleutherAI's `lm-evaluation-harness`.

Perplexity says the language model is intact; the standard zero-shot suite
(ARC, HellaSwag, PIQA, WinoGrande, BoolQ, ...) says whether it can still do
things, and the pruning papers report both. Re-implementing those tasks and
their prompt formats would only produce numbers nobody can compare, so this
is a deliberately thin wrapper: hand the harness your (possibly pruned,
possibly unevenly-headed) in-memory model and read back the metrics.

`lm-eval` is imported lazily, so this module costs nothing unless called.
It was written against the lm-eval 0.4 interface (`HFLM`, `simple_evaluate`)
and is only tested with a stand-in for that interface, not with the real
package.
"""

DEFAULT_TASKS = ("arc_easy", "arc_challenge", "hellaswag", "piqa", "winogrande", "boolq")


def zero_shot_eval(model, tokenizer, tasks=DEFAULT_TASKS, batch_size: int = 8,
                   num_fewshot: int = 0, limit=None) -> dict:
    """`{task: {metric: value}}` for `model`, using only numeric metrics.

    `limit` (an int count or a fraction) evaluates a subset of each task for
    a quick check; leave it `None` for numbers you intend to report. The
    model is used as it is, so pruned layers with different head counts are
    fine as long as `model.forward` works.
    """
    try:
        import lm_eval
        from lm_eval.models.huggingface import HFLM
    except ImportError as error:
        raise ImportError(
            "zero_shot_eval needs EleutherAI's lm-evaluation-harness: pip install lm-eval"
        ) from error
    wrapped = HFLM(pretrained=model, tokenizer=tokenizer, batch_size=batch_size)
    report = lm_eval.simple_evaluate(model=wrapped, tasks=list(tasks), num_fewshot=num_fewshot,
                                     limit=limit)
    return {
        task: {name: value for name, value in metrics.items()
               if isinstance(value, (int, float)) and not isinstance(value, bool)}
        for task, metrics in report["results"].items()
    }
