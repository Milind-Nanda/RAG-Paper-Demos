"""
Misconception 5: "Top-K retrieval is sufficient."

Run: python illustrations/06_mmr_diversity_vs_topk.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from reranker import MMRReranker


def run(seed: int = 4, d: int = 32):
    rng = np.random.default_rng(seed)

    def unit(v):
        return v / np.linalg.norm(v)

    # Five near-identical "founding date" chunks (as if the same fact was
    # stated with minor wording variation across five versioned documents),
    # plus one topically distinct "policy change" chunk a multi-hop question
    # actually needs.
    base = unit(rng.standard_normal(d))
    founding_embeddings = {f"founding_{i}": unit(base + 0.02 * rng.standard_normal(d)) for i in range(5)}
    policy_embedding = {"policy_change": unit(rng.standard_normal(d))}
    chunks = {**founding_embeddings, **policy_embedding}

    query_embedding = unit(base + 0.01 * rng.standard_normal(d))
    candidates = [{"chunk_id": cid, "text": cid, "embedding": emb} for cid, emb in chunks.items()]

    top_k = MMRReranker(lam=1.0).rerank(query_embedding, [dict(c) for c in candidates], top_k=3)
    mmr = MMRReranker(lam=0.5).rerank(query_embedding, [dict(c) for c in candidates], top_k=3)

    print("Plain Top-K (MMRReranker with lam=1.0, i.e. no diversity pressure):")
    print(" ", [c["chunk_id"] for c in top_k])
    print("\nMMR (lam=0.5, relevance + diversity):")
    print(" ", [c["chunk_id"] for c in mmr])

    return top_k, mmr


if __name__ == "__main__":
    run()
