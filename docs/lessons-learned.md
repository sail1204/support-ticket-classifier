# Lessons from Building an Eval-Driven RAG Ticket Classifier

## What was built

A support-ticket classifier: for a new ticket, TF-IDF retrieval finds the *k* most textually similar tickets from a ~19,000-ticket labeled pool, an LLM (Claude, OpenAI, or Gemini — selectable per request) predicts Queue/Priority/Type/Tags using those as few-shot worked examples, and a held-out Eval Set (never seen by retrieval) grades every prediction against real ground truth. A Prompt Editor, an Eval Harness, and an append-only Eval History turned "does this change actually help?" from a guess into something you click a button and check.

Every finding below is pulled from real runs against this system — logged eval numbers, actual API errors, and live before/after comparisons — not reasoning about how it should behave in theory. That distinction turned out to be the whole point.

---

## 1. Bugs that look like model problems usually aren't

Three separate issues surfaced early that all had the same shape: something looked like "the model is bad at this" but was actually a plumbing bug upstream of the model ever seeing the data.

**NaN → invalid JSON.** 1,461 of 20,000 rows (7.3%) had a missing `subject` field — pandas represents that as `NaN`, a float, and Python's `json` module serializes `NaN` as the literal (non-spec-compliant) token `NaN`, which browsers' `JSON.parse()` rejects outright. The symptom looked like a frontend bug; the fix was `.fillna("")` at load time, in `data.py`, before the value ever reached a prompt or an API response.

**A schema that was rejected by the API, not by the model.** Claude's structured-output schema validator does not support `minItems`/`maxItems` on array types — the very first real API call to constrain `tags` to 2-8 items 400'd immediately. The fix moved that guidance into prompt text instead of the schema. Worth noting: this is exactly the kind of thing that looks like "I did something wrong" when it's actually "the API's current constraints don't match what I assumed" — confirmed against live docs, not fixed by guessing at a workaround.

**A leak-detection check that always passed for the wrong reason.** The pool/eval split called `reset_index(drop=True)` on both halves *before* checking `set(pool.index) & set(eval_set.index)` for overlap — since both indices restart at 0 after a reset, the overlap check was structurally guaranteed to look clean regardless of whether a real leak existed. The assertion had to run on the original indices, before any reset. This one is the most dangerous of the three: it wouldn't have thrown an error, it would have silently made accuracy numbers untrustworthy forever.

**The lesson:** before trusting an accuracy number, verify the pipeline that produced it isn't quietly lying to you. All three bugs here were invisible to a surface read of the code — they only showed up by running the real thing against real data.

---

## 2. Class imbalance and category overlap silently cap accuracy

A 30-ticket eval came back at **~63-67% queue accuracy** — noticeably below what "similar past tickets as worked examples" ought to achieve. The diagnosis, not a guess:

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

A **22x gap** between the largest and smallest queue. Rare-queue tickets have far fewer same-queue neighbors to be retrieved, so retrieval statistically favors surfacing lookalikes from a much bigger neighboring queue — and the few-shot examples pull the prediction along with them. A real confusion example from an early run: a genuinely `Returns and Exchanges` ticket about a data-security incident was predicted `Product Support` — both are defensible reads of the same text, and TF-IDF has no way to draw a line the dataset itself doesn't draw clearly.

Later, at a larger sample, this same pattern reappeared in a different form: "Technical Support" acted as a queue-confusion magnet, absorbing tickets that should have gone to Returns and Exchanges, Product Support, Service Outages and Maintenance, and Customer Service. Same root cause (overlapping category boundaries, uneven pool depth), different symptom.

**The lesson:** a flat accuracy number on an imbalanced, ambiguous taxonomy can look mediocre for structural reasons that have nothing to do with the model or the prompt being "wrong." The fix has to match the actual cause — which means diagnosing with a real confusion matrix and a real class-distribution table before reaching for a solution. (Full option comparison in `docs/eval-accuracy-case-study.md`.)

---

## 3. Small samples lie — and they lied twice, in different ways

**First time — a prompt fix that didn't survive a bigger sample.** A 15-ticket eval showed a queue/priority disambiguation prompt fix improving priority accuracy by **+6.7%**. Encouraging — until a properly-sized 30-ticket run on the *same* fix showed **0% effect** on priority (isolated version) or **+3.3% priority alongside a -3.3% queue regression** (combined version). The 15-ticket result wasn't just noisy, it was actively misleading — it would have shipped a change that didn't help, based on evidence that looked solid at the time.

**Second time — a model ranking that reordered itself.** Seven provider/model combinations were compared at n=15 (same fixed seed, same prompt, same k=8):

| Model | n=15 avg (Q+P+T) |
|---|---:|
| gpt-5.6 | 84.4% |
| claude-opus-5 | 82.2% |
| gemini-3.6-flash | 82.2% |
| claude-sonnet-5 | 75.6% |
| gemini-3.5-flash-lite | 68.9% |
| gpt-4o-mini / claude-haiku-4-5 | 64.4% |

The top 3 were re-run at n=30:

| Model | n=30 avg (Q+P+T) | Change from n=15 |
|---|---:|---:|
| gpt-5.6 | 74.4% | -10.0 pts |
| gemini-3.6-flash | 73.3% | -8.9 pts |
| claude-opus-5 | 68.9% | -13.3 pts |

Every model dropped 9-13 points. More importantly, the *ranking changed*: `claude-opus-5` and `gemini-3.6-flash` were tied for 2nd at n=15; at n=30, `gemini-3.6-flash` pulled clearly ahead of `claude-opus-5`, which fell to last. A decision made off the n=15 numbers alone would have picked between two options that data couldn't actually distinguish.

**The lesson:** n=15 is enough to form a hypothesis, not enough to act on. Both real cases here moved by roughly 10 points and, in the model case, changed the actual ranking — not just the margins. The fix isn't "use bigger samples always" (cost is real), it's "don't treat a small-sample win as settled until it's checked at a size where the result stops moving."

---

## 4. Retrieval breadth beat prompt engineering — a genuine, replicated win

Not everything measured turned out negative. Increasing few-shot retrieval breadth from k=5 to k=8 (same 30-ticket sample, same prompt) gave a real **+10% priority accuracy** improvement with no regression on queue, type, or tags. This became the new default (`config.NUM_FEWSHOT_EXAMPLES = 8`), and — notably — it beat two different hand-written prompt disambiguation attempts tried around the same time, neither of which held up at n=30 (see Lesson 3).

**The lesson:** "give the model more real evidence" outperformed "tell the model more rules" in this case. That's not a universal law — it's one measured result — but it's exactly the kind of finding that only shows up if prompt tweaks and retrieval tweaks get compared on the same footing instead of one being assumed superior.

---

## 5. Model choice is a real, measurable variable — not a vibe pick

Beyond the ranking instability in Lesson 3, the n=30 comparison surfaced a trade-off invisible in the headline accuracy numbers:

| Model | Queue+Priority+Type avg | Tag overlap |
|---|---:|---:|
| gpt-5.6 | 74.4% | **4.8%** |
| gemini-3.6-flash | 73.3% | 8.5% |
| claude-opus-5 | 68.9% | 8.4% |

`gpt-5.6`'s tag overlap was roughly half of the other two's — **at both n=15 (3.1%) and n=30 (4.8%)**, so it replicated, it isn't noise. A model can lead on the metric you're looking at and quietly lag on one you weren't watching as closely. The final pick (`gemini-3.6-flash`, set as the app's default) came down to: statistically tied with `gpt-5.6` on label accuracy (a 1.1-point gap is noise at n=30), meaningfully better on tags, and the cheap/fast tier rather than a flagship model.

**The lesson:** provider and model are hyperparameters like any other — they belong in the eval harness, compared on a fixed sample, not chosen by reputation. And a single headline metric can hide a real cost sitting in a different column.

---

## 6. A "computed" confidence score can still be quietly broken

The classifier's per-category confidence score was designed from the start to be computed from real retrieval evidence rather than the LLM's self-reported certainty (which is known to be poorly calibrated). That design choice was correct — but the specific formula still had a bug, and it only showed up when checked against a case where a strong match actually existed:

**The bug:** confidence averaged *every* retrieved example equally — a near-duplicate match (similarity 0.85) that agreed with the prediction counted exactly the same as six or seven barely-related ones (similarity ~0.10) that didn't. A ticket with "1 excellent match + 7 irrelevant ones" and a ticket with "8 mediocre, evenly-split matches" produced nearly identical, low confidence scores — even though only one of those scenarios should actually raise concern.

**The fix:** weight each retrieved example's vote by its own similarity (so a near-duplicate dominates and a weak match barely counts), and base "how strong was our retrieval" on the *best* match found, not the average across all k.

**Verified live, on real data, not just in theory:**
- A ticket where 5 of 8 examples agreed *and* were the closest matches: confidence moved from 70.9% (old formula) to 76.4% (new).
- A ticket where only 1 of 8 agreed, and it was the *weakest* match: the new formula correctly suppressed weighted agreement to 8.3% (vs. the old flat 12.5%).

**And an honest limitation the fix itself surfaced:** in that second test, overall confidence still landed at 44.7%, not near-zero, because the "how strong was our best match" component doesn't check whether that best match *agrees* with the prediction — only that something similar was found at all. A strongly-disagreeing top match can still prop the number up. This wasn't hidden after finding it; it's flagged as the next thing to check, ideally by calibrating the score against the eval harness (does "90% confidence" actually mean ~90% correct?) before trusting it for a real routing decision.

**The lesson:** "computed, not self-reported" is necessary but not sufficient for a trustworthy confidence score. Every averaging step is a place information can get diluted, and a metric only earns the right to gate a real decision (route to a human vs. auto-process) after it's been checked against real outcomes — the same standard applied to everything else in this project. (Full diagnosis in `docs/confidence-score-design-case-study.md`.)

---

## 7. The meta-lesson: cheap measurement is what made all of the above possible

None of lessons 2-6 would have been found by staring at code or reasoning from first principles. They came from a Prompt Editor that made testing a hypothesis a page reload instead of a code-edit-and-restart cycle, an Eval Harness that turned "did that help?" into a button click, and an Eval History that kept every real run's numbers around to compare instead of trusting memory. The recurring failure mode across this whole project wasn't bad ideas — the prompt fixes were reasonable, the original confidence formula was a defensible first design — it was **trusting a result before the tooling existed to cheaply check it at a size that wouldn't lie.**

**The one-line version:** every real improvement in this project came from measuring something that was previously assumed. Every false start came from skipping that step, even briefly.

---

## Open items (stated plainly, not swept under the rug)

- **Gemini's free-tier rate limiting (429s)** was diagnosed but never fixed — sequential eval calls can exceed the free-tier RPM cap. Options (upgrade tier, retry-with-backoff, restrict Gemini to single classifies) were identified, not built.
- **The confidence score's retrieval_strength component** doesn't yet distinguish "found something similar" from "found something similar that agrees" — see Lesson 6. A calibration pass against the eval harness is the planned next step, not yet run.
- **Tags are still graded by Jaccard overlap on free text**, not semantic similarity — an LLM-as-judge could plausibly do better here specifically (queue/priority/type have real ground truth and don't need it; tags are the one place a judge model fits naturally), but this was discussed and deferred, not implemented.
