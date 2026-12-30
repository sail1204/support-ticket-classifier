# Case Study: Diagnosing Low Queue Accuracy in a RAG Few-Shot Ticket Classifier

## The system

A support-ticket classifier built with retrieval-augmented few-shot prompting: for a new ticket, a TF-IDF index finds the *k* most textually similar tickets from a labeled reference pool, those are shown to Claude as worked examples, and Claude predicts the ticket's Queue, Priority, Type, and Tags via a schema-constrained (structured output) API call. Every prediction can be checked against a held-out evaluation set the retriever never sees, and each result carries a computed (not self-reported) confidence score per category.

## The problem

A 30-ticket evaluation run — deterministic, since the eval harness samples the same held-out tickets every time (`random_state` is fixed) — came back at **~63% Queue accuracy**. That's noticeably below what "similar past tickets as worked examples" ought to achieve, so it was worth diagnosing rather than shrugging off.

## Root-causing it (not guessing)

Two concrete pieces of evidence, pulled from real runs and the raw dataset rather than assumed:

**1. Categories genuinely overlap.** In a smaller test run, a ticket about a data-security incident had the true label `Returns and Exchanges` but was predicted `Product Support`. Both are defensible reads of the same ticket text — `Technical Support`, `IT Support`, `Product Support`, and `General Inquiry` all describe overlapping flavors of "something is broken," and a word-overlap retrieval method (TF-IDF) has no way to draw a sharp line the dataset itself doesn't draw clearly.

**2. Severe class imbalance in the reference pool:**

| Queue | Tickets | Share |
|---|---:|---:|
| Technical Support | 5,824 | 29.1% |
| Product Support | 3,708 | 18.5% |
| Customer Service | 3,152 | 15.8% |
| IT Support | 2,292 | 11.5% |
| Billing and Payments | 2,086 | 10.4% |
| Returns and Exchanges | 1,001 | 5.0% |
| Service Outages and Maintenance | 764 | 3.8% |
| Sales and Pre-Sales | 572 | 2.9% |
| Human Resources | 338 | 1.7% |
| General Inquiry | 263 | 1.3% |

A **22x gap** between the largest and smallest queue. For a genuinely `Returns and Exchanges` ticket, the retrieval index simply has far fewer same-queue candidates to surface — so it's statistically more likely to retrieve lookalike tickets from a much bigger neighboring queue instead, and the few-shot examples pull the prediction along with them.

**A related, separately-scoped factor:** retrieval itself is TF-IDF (word-overlap), not semantic embeddings. This compounds both problems above — semantically similar-but-differently-worded tickets are missed, and majority classes have more "vocabulary surface area" to match against by sheer volume. Switching to embeddings-based retrieval would likely help more than any fix below, but it's a bigger architectural change (new dependency, possibly a new API key) and is treated as a separate decision rather than bundled in here.

## Solution options

### For class imbalance

| Option | What it does | Pros | Cons |
|---|---|---|---|
| **Macro-averaged metrics** | Score each queue separately and average those, instead of one flat accuracy dominated by the biggest class. | Cheap — no architecture change; immediately surfaces *which* classes are actually failing; essential diagnostic to have before changing anything else. | Doesn't fix anything by itself, only measures better; per-class scores get noisy with few eval examples in small queues. |
| **Balanced / weighted retrieval** | Bias the top-k retrieval toward including at least one candidate from underrepresented queues, above some similarity floor, instead of pure highest-similarity-wins. | Targets the failure at its actual source (retrieval); no retraining needed; tunable. | Risks injecting low-similarity, less-relevant examples into the prompt just to satisfy diversity — that's noise, not signal; adds tuning complexity (what's the right floor?). |
| **Resampling the pool** (oversample rare queues / undersample common ones) | Classic ML technique to flatten the class distribution before use. | Simple, well-understood. | Oversampling a retrieval pool just duplicates the same ticket text — a k-NN search will find the same duplicate multiple times, adding little real information; undersampling throws away legitimate majority-class diversity. Better suited to trained classifiers than to retrieval-based systems. |
| **Base-rate guidance in the prompt** | Tell the model explicitly that some categories are rare, so it doesn't default to common ones out of habit. | Trivial to implement (one sentence); instantly reversible; cheap to test. | LLM prompt nudges are unreliable and hard to verify are actually being followed; risk of overcorrection (second-guessing genuinely common categories); needs to be measured, not assumed. |

### For overlapping / ambiguous categories

| Option | What it does | Pros | Cons |
|---|---|---|---|
| **Confidence-based routing** | Don't force an answer when the model isn't sure — flag low-confidence predictions for human review or a catch-all queue instead. | Doesn't require solving the ambiguity, just handles it honestly; keeps a human in the loop only for the hard cases; low engineering risk. | Doesn't raise raw accuracy, just manages risk; requires a downstream review process to actually act on the flag; "low confidence" threshold is itself a judgment call. |
| **Explicit disambiguation rules in the prompt** | Replace a bare list of category names with concrete decision criteria for the confusable pairs (e.g., "hardware fault → IT Support; software behavior → Technical Support"). | Directly targets the root cause; cheap to write and A/B test; no architecture change. | Brittle — rules can be incomplete or contradict real edge cases; needs domain expertise to write well; prompt bloat if too many rules accumulate; needs re-tuning as the taxonomy evolves. |
| **Hierarchical taxonomy** | Group overlapping categories under a shared parent (e.g., "Technical" ⊃ {Technical Support, IT Support, Product Support}); only force the fine-grained call where it actually matters. | Matches how people often reason about these categories anyway; can sharply raise "coarse" accuracy even if fine-grained accuracy is unchanged; more forgiving to downstream systems that only need coarse routing. | Bigger structural change (taxonomy, schema, evaluation definition of "correct" all need rework); may need business sign-off since it changes how tickets are actually routed operationally. |
| **Accept an inherent ceiling** | Recognize that some tickets are genuinely ambiguous even to a human, and measure/audit rather than chase 100%. | Realistic; avoids over-engineering toward an unattainable target; cheap — just needs a review process using tooling that may already exist (e.g. a case-by-case comparison table). | Doesn't improve the system automatically; requires manual review time; "acceptable" is subjective and needs stakeholder agreement. |

## Cheap-first vs. structural

Roughly in order of effort, cheapest first:

1. **Measure better** (macro-averaged / per-class accuracy) — always do this first; it's the diagnostic, not the fix.
2. **Prompt-level nudges** (base-rate guidance, disambiguation rules) — fast to try, fast to revert, effect must be measured before trusting it.
3. **Confidence-based routing** — moderate effort, doesn't raise accuracy but changes what happens to the failures.
4. **Retrieval-level changes** (balanced retrieval, embeddings) — more engineering, addresses the failure closer to its actual source.
5. **Taxonomy restructuring** (hierarchy) — highest effort and the most organizationally disruptive, but potentially the most durable fix if the categories are genuinely too fine-grained for the business's own tolerance.

The general lesson: a flat accuracy number on an imbalanced, ambiguous taxonomy can look mediocre for structural reasons that have nothing to do with the model or the prompt being "wrong" — the fix has to match the actual cause, which means diagnosing with real numbers (a confusion matrix, a class distribution, concrete failure examples) before reaching for a solution.
