# Queue Routing Confidence Plan

## Goal

Design a confidence score that can safely decide:

- `auto_route`: send the ticket directly to the predicted queue.
- `human_review`: ask a person to choose or confirm the queue.

This should be a **queue-routing confidence**, not a generic classifier confidence and not an eval accuracy number. The score should estimate:

> Given this ticket and this predicted queue, how likely is the queue prediction to be correct?

## What I would change now

### 1. Rename the current confidence concept

Current behavior in `ticket_classifier/classify.py` computes confidence from the few-shot examples shown to the LLM.

That should not be treated as final routing confidence. Rename it conceptually to:

```text
retrieval_backed_confidence
```

Reason: it is a useful signal, but it is not calibrated yet. A score is only routing-safe after eval data proves that high scores really correspond to high correctness.

### 2. Separate few-shot selection from confidence evidence

Do not use the same small `k=8` examples for both:

- examples shown to the LLM
- confidence scoring

Use two retrieval sizes:

```python
FEWSHOT_K = 8
CONFIDENCE_CANDIDATE_K = 50
```

Reason: the prompt needs a compact, high-quality set. Confidence needs a wider evidence pool so one unlucky or imbalanced few-shot set does not dominate the routing decision.

### 3. Add balanced few-shot selection

Current behavior selects the nearest `k` tickets overall. That can flood the prompt with majority queues.

New behavior:

```text
1. Retrieve top 40-50 candidates by similarity.
2. Group candidates by queue.
3. Pick the strongest candidate per queue first, if similarity is above a floor.
4. Fill remaining slots by similarity.
5. Cap each queue at 2 examples unless there are not enough alternatives.
```

Suggested starting constants:

```python
FEWSHOT_POOL_K = 50
FEWSHOT_K = 8
MAX_EXAMPLES_PER_QUEUE = 2
MIN_BALANCED_EXAMPLE_SIMILARITY = 0.12
```

Reason: this keeps examples relevant while preventing a dominant class from becoming the whole prompt.

### 4. Compute queue confidence from the wider candidate pool

For queue routing, ignore priority/type confidence at first. The operational gate is about queue correctness.

For the predicted queue, compute:

```text
weighted_support =
  sum(similarity for candidates where queue == predicted_queue)
  /
  sum(similarity for all candidates)
```

```text
runner_up_support =
  max weighted support among non-predicted queues
```

```text
margin =
  weighted_support - runner_up_support
```

```text
top_match_strength =
  min(best_similarity / STRONG_SIMILARITY, 1.0)
```

```text
evidence_concentration_penalty =
  penalty when confidence depends on only one strong ticket and the rest disagree
```

Initial raw score:

```text
raw_queue_confidence =
  0.40 * weighted_support
+ 0.30 * normalized_margin
+ 0.20 * top_match_strength
+ 0.10 * balanced_support
```

Where:

```text
normalized_margin = clamp((margin + 1) / 2, 0, 1)
balanced_support = min(number_of_supporting_queues_or_examples_signal, 1)
```

The exact formula can be tuned, but the score must expose its parts in the API response.

### 5. Add calibration from eval results

Raw confidence is not enough. Use held-out eval runs to learn whether the score is trustworthy.

For each eval case, store:

```json
{
  "pred_queue": "Billing and Payments",
  "true_queue": "Billing and Payments",
  "queue_correct": true,
  "raw_queue_confidence": 0.91,
  "weighted_support": 0.78,
  "margin": 0.31,
  "top_match_strength": 1.0
}
```

Then bucket by predicted queue and confidence range:

```text
Billing and Payments, 0.90-1.00 -> 47/50 correct = 94% precision
Billing and Payments, 0.80-0.90 -> 35/46 correct = 76% precision
Human Resources, 0.90-1.00 -> 12/16 correct = 75% precision
```

The calibrated confidence used for routing should be:

```text
calibrated_queue_confidence =
  observed precision for this predicted queue in this score bucket
```

If a bucket has too few examples, back off to a broader bucket or global calibration.

### 6. Use per-queue thresholds

Do not use one global threshold.

Each queue should have its own threshold because:

- some queues are more ambiguous
- some queues have higher business risk if wrong
- rare queues have noisier evidence

Suggested initial policy:

```json
{
  "Technical Support": 0.95,
  "Customer Service": 0.95,
  "Billing and Payments": 0.97,
  "Product Support": 0.95,
  "IT Support": 0.96,
  "Returns and Exchanges": 0.97,
  "Sales and Pre-Sales": 0.94,
  "Human Resources": 0.98,
  "Service Outages and Maintenance": 0.98,
  "General Inquiry": 0.96
}
```

Reason: sensitive or operationally expensive mistakes should need stronger evidence.

### 7. Return a routing decision object

`classify_ticket(..., return_details=True)` should include:

```json
{
  "routing": {
    "decision": "auto_route",
    "predicted_queue": "Billing and Payments",
    "queue_confidence": 0.94,
    "raw_queue_confidence": 0.91,
    "threshold": 0.97,
    "reason": {
      "weighted_support": 0.78,
      "runner_up_queue": "Customer Service",
      "runner_up_support": 0.47,
      "margin": 0.31,
      "top_match_similarity": 0.62,
      "supporting_examples": 18,
      "candidate_count": 50,
      "calibration_source": "Billing and Payments 0.90-1.00 bucket"
    }
  }
}
```

If calibrated confidence is below threshold:

```json
{
  "decision": "human_review"
}
```

### 8. Track two rollout metrics

For the gate, the key metrics are:

```text
automation_coverage = auto_routed / total_tickets
auto_route_precision = correct_auto_routes / auto_routed
```

Optimize for precision first. Coverage can increase later.

Initial target:

```text
auto_route_precision >= 95%
```

If that only auto-routes 20-30% of tickets at first, that is acceptable. A conservative gate is useful; an overconfident gate creates cleanup work.

## Suggested implementation order

### Phase 1: Measurement

Add macro/per-queue eval metrics and save per-case confidence features.

Deliverables:

- per-queue precision
- per-queue recall
- queue confidence bucket report
- automation coverage simulation for candidate thresholds

### Phase 2: Retrieval

Add a balanced few-shot selector while preserving pure nearest-neighbor retrieval for comparison.

Deliverables:

- `top_k_candidates(subject, body, k=50)`
- `select_balanced_fewshots(candidates, k=8)`
- eval comparison: pure top-k vs balanced few-shot

### Phase 3: Confidence

Add queue-only confidence from the wider candidate pool.

Deliverables:

- `queue_confidence_features(predicted_queue, candidates)`
- raw queue confidence score
- explanation object returned from classification

### Phase 4: Calibration

Use eval history to map raw confidence to observed precision.

Deliverables:

- calibration table by predicted queue and confidence bucket
- fallback logic for sparse buckets
- calibrated queue confidence

### Phase 5: Gate

Add routing decisions and threshold simulation.

Deliverables:

- per-queue threshold config
- `auto_route` vs `human_review`
- report showing precision and coverage at current thresholds

## What not to do

- Do not ask the LLM for its own confidence and trust it directly.
- Do not use raw top-k agreement as the automation gate.
- Do not use one global threshold for every queue.
- Do not optimize for overall accuracy when the business question is safe automation.
- Do not increase auto-route coverage until auto-routed precision is proven on held-out evals.

## Bottom line

The current score is a useful first diagnostic, but it is not strong enough to gate automation. I would redesign it into a calibrated, queue-specific routing confidence with wider retrieval evidence, balanced few-shots, per-queue thresholds, and precision/coverage reporting.
