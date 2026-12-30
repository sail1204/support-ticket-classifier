# Case Study: A Confidence Score That Averaged Away Its Own Best Evidence

## The system

The same RAG few-shot ticket classifier as the accuracy case study: a TF-IDF retriever finds the *k* most textually similar past tickets for a new one, an LLM (Claude, OpenAI, or Gemini — selectable) predicts Queue/Priority/Type/Tags using those as worked examples, and each prediction carries a **computed, per-category confidence score** — not the LLM's self-reported certainty (which is known to be poorly calibrated), but a number derived after the fact from how much the retrieved evidence actually backs up the prediction.

The stated purpose of that score wasn't cosmetic: the intent is to use it for a real operational decision — **should this ticket be auto-processed straight to the database, or routed to a human?** That's a much higher bar than "a nice number on a panel." A confidence score used to gate automation has to be trustworthy at the tail ends: high should really mean safe-to-automate, low should really mean send-it-to-a-person.

## The problem

The score was frequently coming back low even on tickets that, on inspection, had a genuinely strong retrieved match. That's a serious problem for the stated use case — if a great match still shows low confidence, the number can't be trusted to gate automation, and the tool becomes unusable for the one decision it was built to support.

## The formula, and where it breaks

```python
avg_similarity = sum(e["similarity"] for e in examples) / n
retrieval_strength = min(avg_similarity / config.STRONG_SIMILARITY, 1.0)

def _category(field):
    n_agree = sum(1 for e in examples if e[field] == prediction[field])
    agreement = n_agree / n
    confidence = (agreement + retrieval_strength) / 2
```

Both `agreement` and `retrieval_strength` are **plain averages across all *k* retrieved examples, with every example weighted equally** — a near-duplicate ticket counts exactly the same as a barely-related one pulled in just to fill out the *k* slots.

Worked example, `k=8`:

| Example | Similarity | Same predicted queue? |
|---|---:|---|
| #1 | 0.85 (near-duplicate) | ✅ |
| #2–#8 (7 examples) | ~0.10 each (weak/unrelated) | ❌ |

This is a genuinely strong signal — a near-duplicate ticket was found and it agrees with the prediction. But the formula sees:
- `agreement` = 1/8 = **12.5%**
- `avg_similarity` ≈ (0.85 + 7×0.10)/8 ≈ **0.19**, so `retrieval_strength` ≈ 0.19/0.5 ≈ **38%**
- `confidence` = (12.5% + 38%) / 2 ≈ **25%**

A confidence of ~25% reads as "don't trust this" — but the actual evidence includes a near-duplicate match that agreed with the prediction. The formula can't distinguish **"1 excellent match + 7 irrelevant ones"** from **"8 genuinely mediocre, evenly-split matches"**; both produce a similarly low number, even though only one of those scenarios should actually worry you.

## Root cause

Retrieval breadth (`k=8`, chosen because it measurably improved raw accuracy — see the earlier accuracy case study) and confidence *reliability* are in tension. A wider `k` gives the LLM more context to work with, which helped accuracy. But the same wider `k` means more low-similarity examples get folded into an unweighted average, which dilutes the confidence signal exactly when a strong match exists among weaker ones. **A fix that was correct for one metric (accuracy) quietly broke another (confidence trustworthiness)** — because both used the same retrieved set without accounting for the fact that not all *k* examples are equally informative.

## Solution options

| Option | What it does | Pros | Cons |
|---|---|---|---|
| **Similarity-weighted agreement** | Instead of a flat fraction (`n_agree / n`), weight each example's vote by its own similarity: `sum(sim for agreeing examples) / sum(sim for all examples)`. A near-duplicate match dominates the vote; a weak one barely counts. | Directly fixes the diluted-signal problem; still fully explainable (every weight is a real, visible similarity score); no new dependency. | Slightly harder to explain in one sentence than a plain fraction; needs re-deriving the "why is this 74%?" note text. |
| **Best-match retrieval strength** | Base `retrieval_strength` on the *strongest* similarity found (`max(similarities)`), not the average of all *k*. A single 0.85 match isn't erased by 7 weak ones. | Simple one-line change; matches intuition ("did we find something close?" not "were all 8 close?"). | Ignores whether the strong match is an outlier vs. representative; could be paired with weighted agreement above rather than used alone. |
| **Similarity-threshold voting** | Only count examples above some similarity floor (e.g. 0.3) toward agreement at all; ignore weak ones entirely instead of averaging them in. | Conceptually simple; removes noise from the vote outright. | Introduces a new magic-number threshold that itself needs justifying/tuning; a ticket with zero examples above the floor needs a defined fallback (e.g. automatic "low confidence"). |
| **Auto/review/human routing tiers** | Turn the number into an operational decision directly: `confidence >= AUTO_THRESHOLD → auto-process`, `>= REVIEW_THRESHOLD → flag for review`, else `→ human`. | Matches the actual stated use case — a decision, not just a percentage; makes the tool immediately actionable in a pipeline. | Only as good as the confidence number underneath it — doesn't fix the dilution problem by itself, must be layered on top of one of the above; thresholds need real justification (see next row). |
| **Calibration check against the eval harness** | Don't pick `AUTO_THRESHOLD` by feel — run the eval harness, bucket predictions by confidence, and check whether "90%+ confidence" predictions are actually ~90%+ correct in practice. | The only way to know the score is *trustworthy*, not just "improved"; turns threshold-picking into a measured decision instead of a guess; reuses infrastructure (Eval Harness) that already exists. | Requires enough eval volume per confidence bucket to be statistically meaningful; needs to be re-run any time the formula, prompt, model, or `k` changes — it's a recurring check, not a one-time task. |

## Recommended order

1. **Similarity-weighted agreement + best-match retrieval strength together** — these are the direct fix for the diluted-signal bug that started this investigation; cheap, explainable, no new magic numbers.
2. **Calibration check** — before trusting the new formula for real routing decisions, verify it against the eval harness: does high confidence actually predict correctness? This is non-negotiable for the auto-route use case specifically, not optional polish.
3. **Auto/review/human routing tiers** — only once step 2 has produced real threshold numbers to build the tiers on, not before.

The general lesson: a confidence score that's *computed* (as opposed to self-reported by the LLM) is a big improvement over nothing, but "computed" doesn't automatically mean "trustworthy for a real decision." Every averaging step is a place information can quietly get diluted — and a metric only earns the right to gate an automated action after it's been checked against real outcomes, the same way any other part of this system was.
