"""
Loads the ticket dataset and splits it into two non-overlapping parts.

This is the "Dataset" and "Reference Pool / Eval Set" boxes in
docs/architecture.html — open that file and click those boxes for the
visual version of what's explained below.

WHY THE SPLIT MATTERS
----------------------
retrieval.py builds a search index over the Reference Pool and uses it to
find "tickets similar to this one" as few-shot examples for Claude. If we
let that index also contain the tickets we later use to *test* the system
(eval.py), the system could retrieve the near-identical ticket — complete
with its real label sitting right there in the example — and "solve" the
test by copying, not by actually classifying. The held-out Eval Set exists
specifically to make that impossible: it is never given to the retriever,
so at evaluation time the model has genuinely never seen anything close to
verbatim.
"""

import pandas as pd
from sklearn.model_selection import train_test_split

from ticket_classifier import config


def load_dataset() -> pd.DataFrame:
    """
    Load the raw ticket CSV as a DataFrame.

    The real dataset is messy: 1,461 of 20,000 rows (7.3%) have a missing
    `subject`, and 2 have a missing `body` — pandas reads these as NaN
    (a float), not an empty string. Left alone, a NaN eventually reaches
    Flask's jsonify() in web.py, which serializes it as the *literal*
    token `NaN` — valid in Python's json module, but not valid JSON per
    spec, so the browser's JSON.parse() rejects it outright. (This is
    exactly the bug that surfaced live: "Unexpected token 'N' ...
    is not valid JSON".)

    Fixing it here, once, at the source — rather than adding a NaN check
    in every downstream file — means retrieval.py, classify.py, eval.py,
    and web.py all just get clean strings and never have to think about
    it. We fill with "" rather than dropping the rows: a ticket missing
    just its subject line is still a real, usable ticket (body carries
    most of the signal anyway) — dropping them would throw away 7% of
    real data to fix what's really a serialization issue.
    """
    df = pd.read_csv(config.DATA_PATH)
    df["subject"] = df["subject"].fillna("")
    df["body"] = df["body"].fillna("")
    return df


def split_pool_and_eval(
    df: pd.DataFrame | None = None,
    test_size: float = config.EVAL_HOLDOUT_FRACTION,
    random_state: int = config.RANDOM_SEED,
    exclude_indices: set[int] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split the dataset into (reference_pool, eval_set).

    - reference_pool: the larger share (~95% by default). This is what
      retrieval.py is allowed to search.
    - eval_set: the smaller, held-out share (~5% by default). Never
      searched — only used by eval.py to grade predictions.

    `random_state` is fixed (see config.RANDOM_SEED) so the same rows land
    in the same split every time you run this — reproducibility matters
    here because "which tickets are held out" changes what the eval score
    means.

    exclude_indices removes specific rows (by their original load_dataset()
    index) BEFORE the pool/eval split happens — this is how the golden
    set (see golden_set.py) stays out of the retrieval pool: its tickets
    are never fed to retrieval.py, the same guarantee the regular eval_set
    already had. None (the default) leaves this function's behavior
    completely unchanged for every existing caller.
    """
    if df is None:
        df = load_dataset()
    if exclude_indices:
        df = df.drop(index=[i for i in exclude_indices if i in df.index])

    pool, eval_set = train_test_split(
        df,
        test_size=test_size,
        random_state=random_state,
        shuffle=True,
    )

    # Sanity-check the invariant this whole file exists for: no row can be
    # in both halves. Must run BEFORE reset_index() below — resetting first
    # would make both splits start counting from 0 again, so comparing
    # their indices would compare row *positions*, not row *identities*,
    # and would always show a false "overlap".
    overlap = set(pool.index) & set(eval_set.index)
    assert not overlap, f"leak detected: {len(overlap)} rows in both splits"

    return pool.reset_index(drop=True), eval_set.reset_index(drop=True)


if __name__ == "__main__":
    df = load_dataset()
    pool, eval_set = split_pool_and_eval(df)
    print(f"Full dataset:    {len(df):>6} tickets")
    print(f"Reference pool:  {len(pool):>6} tickets ({100 * len(pool) / len(df):.1f}%)")
    print(f"Eval set:        {len(eval_set):>6} tickets ({100 * len(eval_set) / len(df):.1f}%)")
    print("no overlap between pool and eval set — verified inside split_pool_and_eval().")
