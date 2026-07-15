"""
Hybrid retrieval: fuse dense (vector) and sparse (BM25) candidate lists.

Dense and sparse retrieval fail in largely non-overlapping ways (see
lexical_retriever.py's docstring), so fusing their outputs recovers cases
neither retriever alone handles well. Two fusion strategies are provided,
matching the whitepaper's "Fusion strategies" section:

- weighted_fusion: min-max normalizes each retriever's scores within its
  own candidate list, then takes a weighted sum. Simple, but the quality
  of the fusion depends on how well min-max normalization actually
  equalizes two very differently-shaped score distributions.
- reciprocal_rank_fusion (RRF): ignores raw scores entirely and fuses by
  rank position. Invariant to score scale/distribution, which makes it the
  more robust default -- it doesn't care that BM25 scores are unbounded
  while cosine scores are compressed into a narrow band (Misconception 1).
"""

from __future__ import annotations

from typing import List

import numpy as np

from embeddings import BGEEmbedder
from lexical_retriever import BM25Index
from vector_store import ChromaVectorStore


def _minmax(scores: dict) -> dict:
    vals = list(scores.values())
    lo, hi = min(vals), max(vals)
    if hi == lo:
        return {k: 1.0 for k in scores}
    return {k: (v - lo) / (hi - lo) for k, v in scores.items()}


class HybridRetriever:
    def __init__(
        self,
        embedder: BGEEmbedder,
        vector_store: ChromaVectorStore,
        bm25_index: BM25Index,
        dense_top_k: int = 20,
        sparse_top_k: int = 20,
    ):
        self.embedder = embedder
        self.vector_store = vector_store
        self.bm25_index = bm25_index
        self.dense_top_k = dense_top_k
        self.sparse_top_k = sparse_top_k

    def _candidate_lists(self, query: str):
        query_emb = self.embedder.embed_query(query)
        dense = self.vector_store.query(query_emb, top_k=self.dense_top_k)
        sparse = self.bm25_index.query(query, top_k=self.sparse_top_k)
        return dense, sparse

    def weighted_fusion(self, query: str, alpha: float = 0.5, top_k: int = 5) -> List[dict]:
        """alpha weights dense vs sparse: alpha=1.0 is pure dense, 0.0 is pure sparse."""
        dense, sparse = self._candidate_lists(query)
        dense_scores = {c["chunk_id"]: c["vector_score"] for c in dense}
        sparse_scores = {c["chunk_id"]: c["sparse_score"] for c in sparse}

        text_by_id = {c["chunk_id"]: c["text"] for c in dense}
        text_by_id.update({c["chunk_id"]: c["text"] for c in sparse})

        dn = _minmax(dense_scores) if dense_scores else {}
        sn = _minmax(sparse_scores) if sparse_scores else {}
        all_ids = set(dn) | set(sn)

        fused = {
            cid: alpha * dn.get(cid, 0.0) + (1 - alpha) * sn.get(cid, 0.0)
            for cid in all_ids
        }
        ranked = sorted(all_ids, key=lambda c: -fused[c])[:top_k]
        return [{"chunk_id": c, "text": text_by_id[c], "hybrid_score": fused[c]} for c in ranked]

    def reciprocal_rank_fusion(self, query: str, k: int = 60, top_k: int = 5) -> List[dict]:
        dense, sparse = self._candidate_lists(query)
        dense_rank = {c["chunk_id"]: i for i, c in enumerate(dense)}
        sparse_rank = {c["chunk_id"]: i for i, c in enumerate(sparse)}
        text_by_id = {c["chunk_id"]: c["text"] for c in dense}
        text_by_id.update({c["chunk_id"]: c["text"] for c in sparse})

        all_ids = set(dense_rank) | set(sparse_rank)
        rrf_scores = {}
        for cid in all_ids:
            score = 0.0
            if cid in dense_rank:
                score += 1 / (k + dense_rank[cid] + 1)
            if cid in sparse_rank:
                score += 1 / (k + sparse_rank[cid] + 1)
            rrf_scores[cid] = score

        ranked = sorted(all_ids, key=lambda c: -rrf_scores[c])[:top_k]
        return [{"chunk_id": c, "text": text_by_id[c], "rrf_score": rrf_scores[c]} for c in ranked]
