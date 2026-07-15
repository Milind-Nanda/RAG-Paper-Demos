"""
Retrieval Evaluation: validate this repo's metrics.py against the
whitepaper's exact worked example.

Run: python illustrations/14_retrieval_metrics_validation.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from metrics import (
    dcg_at_k,
    hit_rate_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)


def approx(a, b, tol=1e-2):
    return abs(a - b) < tol


def run():
    # --- Single-query running example from the paper ---
    relevant_chunk_ids = {"chunk_0": 1, "chunk_1": 1}  # binary relevance for recall/precision/hit-rate/MRR
    ranked_results = ["chunk_3", "chunk_0", "chunk_4", "chunk_1", "chunk_2"]

    print("Single-query example (paper's Recall@K / Precision@K section):")
    expected_recall = {2: 0.50, 4: 1.00, 5: 1.00}
    for k, expected in expected_recall.items():
        got = recall_at_k(ranked_results, relevant_chunk_ids, k)
        print(f"  Recall@{k}: {got:.2f}  (paper: {expected:.2f})  {'OK' if approx(got, expected) else 'MISMATCH'}")
        assert approx(got, expected)

    expected_precision = {2: 0.50, 4: 0.50, 5: 0.40}
    for k, expected in expected_precision.items():
        got = precision_at_k(ranked_results, relevant_chunk_ids, k)
        print(f"  Precision@{k}: {got:.2f}  (paper: {expected:.2f})  {'OK' if approx(got, expected) else 'MISMATCH'}")
        assert approx(got, expected)

    got_rr = reciprocal_rank(ranked_results, relevant_chunk_ids)
    print(f"  RR: {got_rr:.2f}  (paper: 0.50)  {'OK' if approx(got_rr, 0.50) else 'MISMATCH'}")
    assert approx(got_rr, 0.50)

    # --- Graded-relevance NDCG example ---
    graded_relevance = {"chunk_0": 2, "chunk_1": 1, "chunk_2": 0, "chunk_3": 0, "chunk_4": 0}
    expected_ndcg = {2: 0.521, 4: 0.640}
    print("\nNDCG@K (graded relevance: chunk_0=2, chunk_1=1, rest=0):")
    for k, expected in expected_ndcg.items():
        got = ndcg_at_k(ranked_results, graded_relevance, k)
        print(f"  NDCG@{k}: {got:.3f}  (paper: {expected:.3f})  {'OK' if approx(got, expected, tol=5e-3) else 'MISMATCH'}")
        assert approx(got, expected, tol=5e-3)

    # --- Three-query set for Hit Rate@K and MRR ---
    eval_ranked = [ranked_results, ["chunk_9", "chunk_8"], ["chunk_5", "chunk_6"]]
    eval_relevant = [relevant_chunk_ids, {"chunk_7": 1}, {"chunk_5": 1}]

    got_hit_rate = sum(hit_rate_at_k(r, rel, 2) for r, rel in zip(eval_ranked, eval_relevant)) / 3
    print(f"\nHit Rate@2 across 3-query eval set: {got_hit_rate:.2f}  (paper: 0.67)  "
          f"{'OK' if approx(got_hit_rate, 0.67, tol=5e-2) else 'MISMATCH'}")
    assert approx(got_hit_rate, 0.67, tol=5e-2)

    got_mrr = sum(reciprocal_rank(r, rel) for r, rel in zip(eval_ranked, eval_relevant)) / 3
    print(f"MRR across 3-query eval set: {got_mrr:.2f}  (paper: 0.50)  "
          f"{'OK' if approx(got_mrr, 0.50) else 'MISMATCH'}")
    assert approx(got_mrr, 0.50)



if __name__ == "__main__":
    run()
