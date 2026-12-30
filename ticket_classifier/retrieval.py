"""
Finds "tickets similar to this one" — the Retrieval Index box in
docs/architecture.html. The "Try it yourself" lab on that page runs the
exact same algorithm (TF-IDF + cosine similarity) in JavaScript over a
40-ticket sample, so you can see the mechanism before or after reading
this file.

HOW IT WORKS
------------
1. Every ticket's `subject + body` text is turned into a TF-IDF vector: a
   list of numbers, one per word in the vocabulary, weighting each word by
   how distinctive it is to that ticket. Common words ("the", "and")
   trend toward zero; rare, topic-specific words ("firmware", "invoice")
   trend high.
2. A new ticket gets vectorized the same way.
3. Cosine similarity measures the angle between the new ticket's vector
   and every pool ticket's vector — a score from 0 (nothing in common) to
   1 (identical word usage). The top-k highest-scoring pool tickets are
   the few-shot examples classify.py hands to Claude.

TF-IDF is not the only way to do this (embeddings would capture *meaning*
rather than *word overlap*), but it needs no API key and no model
download — see the conversation history for the trade-off discussion.
"""

from __future__ import annotations

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from ticket_classifier import config


def _ticket_text(row: pd.Series) -> str:
    """The text we index/search on: subject + body, concatenated."""
    return f"{row['subject']}\n{row['body']}"


class TicketRetriever:
    """
    Wraps a fitted TfidfVectorizer over a Reference Pool of tickets.

    Build once (fitting the vectorizer is the "index build" step), then
    call top_k() as many times as you like — each call is cheap, it's just
    a vector transform + a similarity computation, no re-fitting.
    """

    def __init__(self, pool: pd.DataFrame):
        self.pool = pool.reset_index(drop=True)
        self.vectorizer = TfidfVectorizer()
        self.matrix = self.vectorizer.fit_transform(
            self.pool.apply(_ticket_text, axis=1)
        )

    def top_k(self, subject: str, body: str, k: int = config.NUM_FEWSHOT_EXAMPLES) -> pd.DataFrame:
        """
        Return the k most similar tickets in the pool to (subject, body),
        ranked highest-similarity first, with a `similarity` column added.
        """
        query_text = f"{subject}\n{body}"
        query_vec = self.vectorizer.transform([query_text])
        sims = cosine_similarity(query_vec, self.matrix)[0]

        top_idx = sims.argsort()[::-1][:k]
        result = self.pool.iloc[top_idx].copy()
        result["similarity"] = sims[top_idx]
        return result


if __name__ == "__main__":
    # Standalone sanity check — no ANTHROPIC_API_KEY needed for this file.
    from ticket_classifier.data import load_dataset, split_pool_and_eval

    df = load_dataset()
    pool, eval_set = split_pool_and_eval(df)
    retriever = TicketRetriever(pool)

    # Pick a real held-out ticket and see if retrieval finds topically
    # similar pool tickets — a quick eyeball check before spending API
    # calls on the full pipeline.
    sample = eval_set.iloc[0]
    print("Query ticket (from the held-out eval set, never in the pool):")
    print(f"  Subject: {sample['subject']}")
    print(f"  Queue:   {sample['queue']} / {sample['priority']} / {sample['type']}")
    print()

    neighbors = retriever.top_k(sample["subject"], sample["body"], k=5)
    print(f"Top {len(neighbors)} retrieved neighbors from the Reference Pool:")
    for _, row in neighbors.iterrows():
        print(f"  [{row['similarity']:.3f}] {row['subject']!r} -> {row['queue']} / {row['priority']} / {row['type']}")
