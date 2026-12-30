"""
Builds a curated, stratified, label-audited "golden" evaluation set — a
fixed, versioned file (data/golden_eval_set.csv), distinct from the
random 5% eval_set that data.py's split_pool_and_eval() produces.

WHY THIS IS A SEPARATE THING FROM eval_set
--------------------------------------------
eval_set is a random 5% slice of the dataset. That's fine for "never let
retrieval see these," but it inherits two real problems this project has
already documented:

  1. Rare queues barely show up. General Inquiry (1.3% of the dataset)
     and Human Resources (1.7%) would land only ~13-17 tickets in a
     random 1,000-ticket eval slice — the same "small samples lie"
     problem this project hit twice (see docs/lessons-learned.md),
     just baked permanently into the eval set itself.
  2. Ground truth isn't fully trustworthy as-is. The confidence
     calibration work found a real cluster of "medical data breach"
     tickets labeled low/medium/high priority for near-identical text —
     genuine label noise sitting in the source data.

HOW THIS FILE ADDRESSES BOTH
------------------------------
1. STRATIFIED SAMPLING: up to TARGET_PER_QUEUE candidates are drawn from
   EVERY queue (not proportional to the dataset's 22x imbalance), so
   rare queues get real statistical footing instead of being drowned out.
2. LABEL-QUALITY AUDIT: for each candidate, find its k nearest neighbors
   (TF-IDF, same mechanism as retrieval.py) across the WHOLE dataset and
   check what fraction share its own queue label. A candidate is
   auto-excluded if its neighbor agreement is suspiciously low relative
   to what's *typical* for its own queue (a per-queue baseline, not one
   global threshold) — this specifically avoids penalizing rare queues
   just for being rare (a Human Resources ticket's neighbors are mostly
   non-HR purely because HR is a small slice of the pool; comparing
   against HR's own baseline, not Technical Support's, is what makes
   this fair).

HONEST LIMITATION: this is a heuristic filter, not a perfect audit. A
candidate can be correctly labeled but genuinely unusual (low neighbor
agreement without being mislabeled) and still get excluded, or a
consistently-mislabeled *cluster* (several near-duplicate tickets that
all share the same wrong label) could all agree with each other and
survive. It catches the "this ticket disagrees with its own textual
neighborhood" failure mode specifically — the same failure mode the
medical-data-breach cluster actually was — not every possible labeling
error.
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from ticket_classifier import config
from ticket_classifier.data import load_dataset

GOLDEN_SET_PATH = config.PROJECT_ROOT / "data" / "golden_eval_set.csv"
GOLDEN_SET_EXCLUDED_PATH = config.PROJECT_ROOT / "data" / "golden_eval_set_excluded.csv"

TARGET_PER_QUEUE = 60  # pre-audit candidate count per queue (top of the user-chosen 40-60 range)
BASELINE_SAMPLE_PER_QUEUE = 150  # additional same-queue tickets sampled only to compute that queue's typical neighbor agreement
NEIGHBOR_K = config.NUM_FEWSHOT_EXAMPLES  # same k as production retrieval, so the audit reflects what the real pipeline actually sees


def _ticket_text(row: pd.Series) -> str:
    return f"{row['subject']}\n{row['body']}"


def _neighbor_queue_agreement(sims_row: np.ndarray, self_pos: int, queues: pd.Series, own_queue: str, k: int) -> float:
    """
    Given one row of a (query x full_dataset) similarity matrix, exclude
    the query's own position (self-match, similarity always ~1.0 — not a
    real "neighbor"), take the top k remaining, and return what fraction
    of them share own_queue.
    """
    sims = sims_row.copy()
    sims[self_pos] = -1.0  # exclude self-match
    top_idx = np.argpartition(sims, -k)[-k:]
    top_idx = top_idx[np.argsort(sims[top_idx])[::-1]]
    neighbor_queues = queues.iloc[top_idx]
    return float((neighbor_queues == own_queue).mean())


def build_golden_set(
    df: pd.DataFrame | None = None,
    target_per_queue: int = TARGET_PER_QUEUE,
    random_state: int = config.RANDOM_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """
    Build the golden set. Returns (golden_df, excluded_df, report) —
    report is a dict of per-queue stats (candidates, baseline_agreement,
    excluded_count, final_count) for the manifest doc. Does not touch
    disk; see main() / save() for persistence.
    """
    if df is None:
        df = load_dataset()
    df = df.reset_index(drop=False).rename(columns={"index": "orig_index"})

    print("Fitting one TF-IDF index over the full dataset for the neighbor audit...", file=sys.stderr)
    vectorizer = TfidfVectorizer()
    full_matrix = vectorizer.fit_transform(df.apply(_ticket_text, axis=1))
    queues = df["queue"]

    candidate_positions_by_queue: dict[str, list[int]] = {}
    baseline_positions_by_queue: dict[str, list[int]] = {}

    rng_state = random_state
    for queue in config.QUEUES:
        queue_positions = df.index[df["queue"] == queue].tolist()
        rng = np.random.default_rng(rng_state)
        rng_state += 1  # distinct, still-reproducible draw per queue
        shuffled = rng.permutation(queue_positions)
        n_candidates = min(target_per_queue, len(shuffled))
        candidate_positions_by_queue[queue] = list(shuffled[:n_candidates])
        remaining = shuffled[n_candidates:]
        n_baseline = min(BASELINE_SAMPLE_PER_QUEUE, len(remaining))
        baseline_positions_by_queue[queue] = list(remaining[:n_baseline])

    all_candidate_positions = [p for positions in candidate_positions_by_queue.values() for p in positions]
    all_baseline_positions = [p for positions in baseline_positions_by_queue.values() for p in positions]
    all_query_positions = all_candidate_positions + all_baseline_positions

    print(f"Computing neighbor agreement for {len(all_query_positions)} tickets ({len(all_candidate_positions)} candidates + {len(all_baseline_positions)} baseline)...", file=sys.stderr)
    query_matrix = full_matrix[all_query_positions]
    sims = cosine_similarity(query_matrix, full_matrix)  # shape (len(query_positions), len(df))

    agreement_by_position: dict[int, float] = {}
    for row_i, pos in enumerate(all_query_positions):
        agreement_by_position[pos] = _neighbor_queue_agreement(sims[row_i], pos, queues, queues.iloc[pos], NEIGHBOR_K)

    report = {}
    golden_rows = []
    excluded_rows = []

    for queue in config.QUEUES:
        baseline_positions = baseline_positions_by_queue[queue]
        baseline_agreement = (
            float(np.mean([agreement_by_position[p] for p in baseline_positions]))
            if baseline_positions else 0.0
        )
        # A candidate is flagged if its own neighbor agreement is less than
        # half of what's TYPICAL for its own queue (not one global cutoff —
        # this is what avoids penalizing rare queues for being rare) AND
        # below an absolute floor of 25% (guards against a degenerate,
        # near-zero baseline making the relative test meaningless).
        threshold = max(0.5 * baseline_agreement, 0.0)
        candidates = candidate_positions_by_queue[queue]
        n_excluded = 0
        for pos in candidates:
            row = df.iloc[pos]
            agreement = agreement_by_position[pos]
            record = row.to_dict()
            record["neighbor_agreement"] = round(agreement, 4)
            record["queue_baseline_agreement"] = round(baseline_agreement, 4)
            if agreement < threshold and agreement < 0.25:
                excluded_rows.append(record)
                n_excluded += 1
            else:
                golden_rows.append(record)

        report[queue] = {
            "candidates": len(candidates),
            "baseline_agreement": round(baseline_agreement, 4),
            "excluded": n_excluded,
            "final_count": len(candidates) - n_excluded,
        }
        print(
            f"  {queue:35s} candidates={len(candidates):>3}  baseline_agreement={baseline_agreement:.1%}  "
            f"excluded={n_excluded:>2}  final={len(candidates) - n_excluded:>3}",
            file=sys.stderr,
        )

    golden_df = pd.DataFrame(golden_rows)
    excluded_df = pd.DataFrame(excluded_rows)
    return golden_df, excluded_df, report


def save(golden_df: pd.DataFrame, excluded_df: pd.DataFrame) -> None:
    golden_df.to_csv(GOLDEN_SET_PATH, index=False)
    excluded_df.to_csv(GOLDEN_SET_EXCLUDED_PATH, index=False)


def load_golden_set() -> pd.DataFrame:
    """Load the saved golden set (must have been built via build_golden_set() + save() first)."""
    if not GOLDEN_SET_PATH.exists():
        raise FileNotFoundError(
            f"{GOLDEN_SET_PATH} does not exist yet — run `python3 -m ticket_classifier.golden_set` to build it."
        )
    return pd.read_csv(GOLDEN_SET_PATH)


def golden_set_indices() -> set[int]:
    """
    The original dataset indices (df's row position at load_dataset() time)
    that belong to the golden set — used by data.py's split_pool_and_eval()
    to keep these rows out of the retrieval pool, so retrieval can never
    see (and trivially "solve") a golden-set ticket.
    """
    return set(load_golden_set()["orig_index"].astype(int).tolist())


if __name__ == "__main__":
    golden_df, excluded_df, report = build_golden_set()
    save(golden_df, excluded_df)
    print()
    print(f"Golden set: {len(golden_df)} tickets -> {GOLDEN_SET_PATH}")
    print(f"Excluded (label audit): {len(excluded_df)} tickets -> {GOLDEN_SET_EXCLUDED_PATH}")
