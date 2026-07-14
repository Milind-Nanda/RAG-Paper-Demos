"""
Standard IR metrics for evaluating a ranked list of retrieval results
against graded ground-truth relevance judgments.

All functions take:
  ranked_doc_ids: List[str]      -- doc_ids in the order retrieved (rank 1 first)
  relevance: Dict[str, int]      -- doc_id -> relevance grade (0 = not relevant)
  k: int                         -- cutoff

and are pure functions (no I/O), so they're easy to unit test independently
of the rest of the pipeline.
"""

from __future__ import annotations

import math
from typing import Dict, List


def _binary_relevant_set(relevance: Dict[str, int]) -> set:
    return {doc_id for doc_id, grade in relevance.items() if grade > 0}


def precision_at_k(ranked_doc_ids: List[str], relevance: Dict[str, int], k: int) -> float:
    top_k = ranked_doc_ids[:k]
    if not top_k:
        return 0.0
    relevant_set = _binary_relevant_set(relevance)
    hits = sum(1 for d in top_k if d in relevant_set)
    return hits / len(top_k)


def recall_at_k(ranked_doc_ids: List[str], relevance: Dict[str, int], k: int) -> float:
    relevant_set = _binary_relevant_set(relevance)
    if not relevant_set:
        return 0.0
    top_k = set(ranked_doc_ids[:k])
    hits = len(top_k & relevant_set)
    return hits / len(relevant_set)


def hit_rate_at_k(ranked_doc_ids: List[str], relevance: Dict[str, int], k: int) -> float:
    relevant_set = _binary_relevant_set(relevance)
    top_k = ranked_doc_ids[:k]
    return 1.0 if any(d in relevant_set for d in top_k) else 0.0


def reciprocal_rank(ranked_doc_ids: List[str], relevance: Dict[str, int]) -> float:
    relevant_set = _binary_relevant_set(relevance)
    for rank, doc_id in enumerate(ranked_doc_ids, start=1):
        if doc_id in relevant_set:
            return 1.0 / rank
    return 0.0


def dcg_at_k(ranked_doc_ids: List[str], relevance: Dict[str, int], k: int) -> float:
    dcg = 0.0
    for i, doc_id in enumerate(ranked_doc_ids[:k]):
        grade = relevance.get(doc_id, 0)
        if grade > 0:
            dcg += (2 ** grade - 1) / math.log2(i + 2)  # i+2 because rank i=0 -> position 1
    return dcg


def ndcg_at_k(ranked_doc_ids: List[str], relevance: Dict[str, int], k: int) -> float:
    ideal_order = sorted(relevance.values(), reverse=True)[:k]
    idcg = sum((2 ** grade - 1) / math.log2(i + 2) for i, grade in enumerate(ideal_order) if grade > 0)
    if idcg == 0:
        return 0.0
    return dcg_at_k(ranked_doc_ids, relevance, k) / idcg


def evaluate_single_query(
    ranked_doc_ids: List[str], relevance: Dict[str, int], k_values: List[int]
) -> Dict[str, float]:
    metrics = {}
    for k in k_values:
        metrics[f"precision@{k}"] = precision_at_k(ranked_doc_ids, relevance, k)
        metrics[f"recall@{k}"] = recall_at_k(ranked_doc_ids, relevance, k)
        metrics[f"hit_rate@{k}"] = hit_rate_at_k(ranked_doc_ids, relevance, k)
        metrics[f"ndcg@{k}"] = ndcg_at_k(ranked_doc_ids, relevance, k)
    metrics["mrr"] = reciprocal_rank(ranked_doc_ids, relevance)
    return metrics


def aggregate_metrics(per_query_metrics: List[Dict[str, float]]) -> Dict[str, float]:
    if not per_query_metrics:
        return {}
    keys = per_query_metrics[0].keys()
    return {
        key: sum(m[key] for m in per_query_metrics) / len(per_query_metrics)
        for key in keys
    }
