"""
Did the classifier actually work? The Eval Harness box in
docs/architecture.html.

Runs classify_ticket() (from classify.py) on every ticket in the held-out
Eval Set — the slice split.py carved off and retrieval.py was never shown
— and compares each prediction to the ticket's real, known labels.

Costs real API calls: one call per evaluated ticket. Use --sample to cap
it for a cheap first run before scaling up.

Run it directly:
    python3 -m ticket_classifier.eval --sample 50
"""

from __future__ import annotations

import argparse
import sys

import pandas as pd

from ticket_classifier import config, providers
from ticket_classifier.classify import classify_ticket
from ticket_classifier.data import load_dataset, split_pool_and_eval
from ticket_classifier.retrieval import TicketRetriever


def _tag_overlap(predicted_tags: list[str], true_tags: list[str]) -> float:
    """
    Jaccard similarity between predicted and true tag sets: how much they
    overlap relative to their combined size. 1.0 = identical sets,
    0.0 = no shared tags. Case-insensitive, since the dataset itself has
    inconsistent casing across near-duplicate tags (see config.py).

    Tags are graded this way — not exact-match accuracy — because they're
    free-text (1,354 unique strings in the real data), so "close enough"
    is the honest question, not "identical."
    """
    pred = {t.strip().lower() for t in predicted_tags}
    true = {t.strip().lower() for t in true_tags}
    if not pred and not true:
        return 1.0
    if not pred or not true:
        return 0.0
    return len(pred & true) / len(pred | true)


def run_eval(
    sample_size: int | None = None,
    k: int = config.NUM_FEWSHOT_EXAMPLES,
    retriever: TicketRetriever | None = None,
    eval_set: pd.DataFrame | None = None,
    client=None,
    provider: str = "claude",
    model: str | None = None,
    static_prompt: str | None = None,
    eval_fixes: str | None = None,
    capture_confidence: bool = False,
) -> dict:
    """
    Run the full pipeline (retrieval -> prompt -> LLM -> parsed labels) on
    the held-out Eval Set and grade every prediction against ground
    truth. Returns a results dict; also prints a human-readable report.

    retriever/eval_set/client are optional: the CLI leaves them None and
    this function builds them itself (loads the CSV, fits TF-IDF fresh,
    builds a client for `provider`). web.py passes its already-built
    versions instead, so clicking "Run Eval" in the browser doesn't refit
    the TF-IDF index or reconstruct a client on every click — same
    underlying pipeline either way, just avoiding redundant work.

    provider selects which LLM every ticket in this run is classified
    with ("claude" / "openai" / "gemini") — lets you compare providers on
    the exact same held-out sample, the same way k or a prompt fix gets
    compared. model narrows that further to a specific model within the
    provider (None = that provider's default, config.PROVIDER_MODELS[provider][0])
    — so a comparison can be "flagship vs. cheap tier of the same
    provider" instead of only "provider vs. provider."

    static_prompt/eval_fixes are passed straight through to every
    classify_ticket() call below — this is what lets a hypothesis typed
    into the web UI's Prompt Editor get tested across a whole eval run,
    not just a single ticket. None means "use classify.py's defaults",
    same as classify_ticket() itself.

    capture_confidence=True calls classify_ticket() with return_details=True
    and records each category's confidence score alongside the prediction
    — this is what calibration_report() (below) needs to check whether the
    confidence score means anything (does "80% confidence" actually predict
    ~80% accuracy?), not just whether the label itself was right. Off by
    default since it costs nothing extra in API calls but does add a bit of
    per-ticket overhead; existing callers are unaffected.
    """
    if retriever is None or eval_set is None:
        pool, loaded_eval_set = split_pool_and_eval(load_dataset())
        if retriever is None:
            retriever = TicketRetriever(pool)
        if eval_set is None:
            eval_set = loaded_eval_set
    if client is None:
        client = providers.build_client(provider)

    if sample_size is not None:
        eval_set = eval_set.sample(n=min(sample_size, len(eval_set)), random_state=config.RANDOM_SEED)

    tag_cols = [f"tag_{i}" for i in range(1, config.MAX_TAGS + 1)]

    rows = []
    errors = 0
    total = len(eval_set)
    for i, (_, ticket) in enumerate(eval_set.iterrows(), start=1):
        print(f"[{i}/{total}] classifying: {ticket['subject'][:60]!r}", file=sys.stderr)
        try:
            result = classify_ticket(
                ticket["subject"], ticket["body"], retriever, client=client, provider=provider, model=model, k=k,
                static_prompt=static_prompt, eval_fixes=eval_fixes, return_details=capture_confidence,
            )
        except Exception as e:  # a single failed call shouldn't kill the whole eval run
            print(f"  -> FAILED: {e}", file=sys.stderr)
            errors += 1
            continue

        pred = result["prediction"] if capture_confidence else result
        true_tags = [ticket[c] for c in tag_cols if isinstance(ticket[c], str)]
        row = {
            "subject": ticket["subject"],
            "true_queue": ticket["queue"],
            "pred_queue": pred.get("queue"),
            "true_priority": ticket["priority"],
            "pred_priority": pred.get("priority"),
            "true_type": ticket["type"],
            "pred_type": pred.get("type"),
            "tag_overlap": _tag_overlap(pred.get("tags", []), true_tags),
        }
        if capture_confidence:
            conf = result["confidence"]
            row["queue_confidence"] = conf["queue"]["confidence"]
            row["priority_confidence"] = conf["priority"]["confidence"]
            row["type_confidence"] = conf["type"]["confidence"]
        rows.append(row)

    results = pd.DataFrame(rows)
    summary = summarize_results(results)
    _print_report(summary, errors, total)
    outcome = {"results": results, "summary": summary, "errors": errors, "total": total}
    if capture_confidence:
        outcome["calibration"] = calibration_report(results)
    return outcome


def calibration_report(results: pd.DataFrame, bucket_edges: list[float] | None = None) -> dict:
    """
    The actual trust check for the confidence score: does a HIGHER
    confidence bucket really correspond to HIGHER accuracy? A confidence
    score that's "computed, not self-reported" can still be miscalibrated
    — this is how you'd know, instead of assuming a more principled-looking
    formula is automatically a trustworthy one (see
    docs/confidence-score-design-case-study.md).

    Requires results produced with capture_confidence=True (i.e. has
    *_confidence columns). Buckets each category's confidence scores into
    ranges (default quartile-ish: <50%, 50-70%, 70-85%, 85-100%) and reports
    the count and real accuracy within each bucket, per category. A
    well-calibrated score should show accuracy climbing bucket to bucket;
    a flat or inverted pattern means the number isn't trustworthy for a
    real decision (e.g. auto-route vs. send-to-human) yet, regardless of
    how principled its formula looks.
    """
    if bucket_edges is None:
        bucket_edges = [0.0, 0.5, 0.7, 0.85, 1.0001]  # 1.0001 so a perfect 1.0 confidence falls in the top bucket

    labels = [f"{int(bucket_edges[i]*100)}-{int(bucket_edges[i+1]*100)}%" for i in range(len(bucket_edges) - 1)]
    # Clamp the top label — 1.0001*100 would print as "100%" anyway via int(), but be explicit.
    labels[-1] = f"{int(bucket_edges[-2]*100)}-100%"

    report = {}
    for category, conf_col, true_col, pred_col in [
        ("queue", "queue_confidence", "true_queue", "pred_queue"),
        ("priority", "priority_confidence", "true_priority", "pred_priority"),
        ("type", "type_confidence", "true_type", "pred_type"),
    ]:
        if conf_col not in results.columns or results.empty:
            report[category] = []
            continue
        buckets = []
        for i in range(len(bucket_edges) - 1):
            lo, hi = bucket_edges[i], bucket_edges[i + 1]
            mask = (results[conf_col] >= lo) & (results[conf_col] < hi)
            subset = results[mask]
            n = len(subset)
            accuracy = float((subset[true_col] == subset[pred_col]).mean()) if n > 0 else None
            buckets.append({"range": labels[i], "n": n, "accuracy": accuracy})
        report[category] = buckets
    return report


def summarize_results(results: pd.DataFrame) -> dict:
    """
    Turn the raw per-ticket results DataFrame into the numbers people
    actually want: per-field accuracy, average tag overlap, and a Queue
    confusion matrix. This is the single source of truth for those
    numbers — both the CLI's printed report (_print_report, below) and
    web.py's JSON /api/eval response are built from this, so they can
    never disagree with each other.

    The confusion matrix is always a full config.QUEUES x config.QUEUES
    grid (filled with 0 where a combination never occurred), not just
    whatever queues happened to show up in a small sample — that keeps
    it a stable shape to render, run to run.
    """
    if results.empty:
        return {
            "n_scored": 0,
            "queue_accuracy": None,
            "priority_accuracy": None,
            "type_accuracy": None,
            "tag_overlap": None,
            "confusion": {t: {p: 0 for p in config.QUEUES} for t in config.QUEUES},
        }

    confusion = {t: {p: 0 for p in config.QUEUES} for t in config.QUEUES}
    for true_q, pred_q in zip(results["true_queue"], results["pred_queue"]):
        if true_q in confusion and pred_q in confusion[true_q]:
            confusion[true_q][pred_q] += 1

    return {
        "n_scored": len(results),
        "queue_accuracy": float((results["true_queue"] == results["pred_queue"]).mean()),
        "priority_accuracy": float((results["true_priority"] == results["pred_priority"]).mean()),
        "type_accuracy": float((results["true_type"] == results["pred_type"]).mean()),
        "tag_overlap": float(results["tag_overlap"].mean()),
        "confusion": confusion,
    }


def _print_report(summary: dict, errors: int, total: int) -> None:
    if summary["n_scored"] == 0:
        print("\nNo successful predictions to report.", file=sys.stderr)
        return

    n = summary["n_scored"]
    print()
    print("=" * 56)
    print(f"EVAL REPORT  ({n} scored / {total} attempted, {errors} failed calls)")
    print("=" * 56)
    print(f"{'Queue accuracy:':<24}{summary['queue_accuracy']:6.1%}")
    print(f"{'Priority accuracy:':<24}{summary['priority_accuracy']:6.1%}")
    print(f"{'Type accuracy:':<24}{summary['type_accuracy']:6.1%}")
    print(f"{'Tag overlap (Jaccard):':<24}{summary['tag_overlap']:6.1%}")

    print()
    print("Queue confusion matrix (rows = true, columns = predicted):")
    confusion_df = pd.DataFrame(summary["confusion"]).T  # rows=true (dict keys), cols=predicted
    print(confusion_df.to_string())
    print()


def _print_calibration(calibration: dict) -> None:
    print("=" * 56)
    print("CONFIDENCE CALIBRATION (does higher confidence mean higher accuracy?)")
    print("=" * 56)
    for category in ("queue", "priority", "type"):
        print(f"\n{category.capitalize()}:")
        for b in calibration[category]:
            acc = f"{b['accuracy']:.1%}" if b["accuracy"] is not None else "n/a"
            print(f"  confidence {b['range']:>9}  ->  n={b['n']:<3}  accuracy={acc}")
    print()


def _cli() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the classifier against the held-out eval set.")
    parser.add_argument("--sample", type=int, default=None, help="Only evaluate this many eval-set tickets (random sample). Omit to run the full held-out set.")
    parser.add_argument("--k", type=int, default=config.NUM_FEWSHOT_EXAMPLES, help="Number of few-shot examples per prediction")
    parser.add_argument("--provider", choices=config.PROVIDERS, default="claude", help="Which LLM provider to evaluate")
    parser.add_argument(
        "--model",
        default=None,
        help="Model id within --provider (default: that provider's first entry in config.PROVIDER_MODELS). "
        "Not validated against the list — the provider's API is the authority.",
    )
    parser.add_argument(
        "--calibrate",
        action="store_true",
        help="Also capture each prediction's confidence score and report accuracy per confidence bucket "
        "(does 'high confidence' actually mean 'more likely correct'?).",
    )
    args = parser.parse_args()

    import os
    env_var = config.PROVIDER_ENV_VARS[args.provider]
    if not os.environ.get(env_var):
        print(
            f"{env_var} is not set. Export it before running eval:\n"
            f"  export {env_var}=...\n",
            file=sys.stderr,
        )
        sys.exit(1)

    outcome = run_eval(sample_size=args.sample, k=args.k, provider=args.provider, model=args.model, capture_confidence=args.calibrate)
    if args.calibrate:
        _print_calibration(outcome["calibration"])


if __name__ == "__main__":
    _cli()
