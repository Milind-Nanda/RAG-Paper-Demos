"""
Late Interaction Retrieval (ColBERT-style MaxSim).


Run: python illustrations/12_late_interaction_colbert.py
"""

import numpy as np


def run():
    # Contextualized token embeddings, dimensionality collapsed to 4 for
    # legibility (real ColBERT uses 128 dims/token). Each row is one token.
    q_tokens = ["rate", "limiting", "idempotency"]
    q_emb = np.array([
        [0.9, 0.1, 0.0, 0.0],  # "rate"
        [0.8, 0.2, 0.0, 0.0],  # "limiting"
        [0.0, 0.0, 0.9, 0.1],  # "idempotency"
    ])

    # Candidate passage: idempotency is discussed in a clause far from the
    # rate-limiting clause. A single pooled embedding for the whole passage
    # would blur both signals into one mediocre vector.
    d_tokens = ["token", "bucket", "rate", "limiter", ",", "separately",
                "idempotency", "keys", "expire", "in", "redis"]
    d_emb = np.array([
        [0.85, 0.15, 0.0, 0.0],
        [0.5, 0.1, 0.0, 0.0],
        [0.9, 0.1, 0.0, 0.0],   # "rate"
        [0.88, 0.12, 0.0, 0.0],  # "limiter"
        [0.1, 0.1, 0.0, 0.0],
        [0.2, 0.2, 0.1, 0.1],
        [0.0, 0.0, 0.88, 0.12],  # "idempotency"
        [0.05, 0.0, 0.6, 0.1],
        [0.0, 0.0, 0.3, 0.2],
        [0.0, 0.0, 0.1, 0.05],
        [0.1, 0.0, 0.4, 0.3],
    ])

    def maxsim(q_emb, d_emb):
        sims = q_emb @ d_emb.T          # [n_query_tokens, n_doc_tokens]
        return sims.max(axis=1).sum()   # each query token keeps its single best match

    def pooled_cosine(q_emb, d_emb):
        # Stand-in for what a bi-encoder would do: mean-pool all tokens
        # into one vector per side, then cosine.
        q_pooled = q_emb.mean(axis=0)
        d_pooled = d_emb.mean(axis=0)
        return float(
            np.dot(q_pooled, d_pooled)
            / (np.linalg.norm(q_pooled) * np.linalg.norm(d_pooled))
        )

    score = maxsim(q_emb, d_emb)
    pooled = pooled_cosine(q_emb, d_emb)

    print(f"MaxSim (late interaction) score: {score:.3f}")
    print(f"Mean-pooled cosine (bi-encoder style) score: {pooled:.3f}")

    return score, pooled


if __name__ == "__main__":
    run()
