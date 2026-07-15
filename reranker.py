"""
Reranking stage(s).

Two independent reranking strategies live here, because they correct two
different failures of first-stage vector search:

- CrossEncoderReranker: vector search (bi-encoder) scores query and passage
  independently, which caps precision on subtle relevance distinctions. A
  cross-encoder jointly attends over (query, passage) pairs and re-scores
  the top-N candidates for relevance.

- MMRReranker: even a perfectly relevance-ranked top-K can be *redundant* --
  several near-duplicate chunks (versioned docs, boilerplate, templated
  content) can all score highly and crowd out a lower-scoring but
  informationally distinct chunk a multi-hop question needs. Maximal
  Marginal Relevance (Carbonell & Goldstein, 1998) re-ranks for a
  relevance/diversity tradeoff instead of relevance alone. It requires the
  candidate *embeddings*, not just their text, so the vector store's
  query() must be asked to include them (see vector_store.py).

The two can be composed: MMR to pick a diverse candidate pool, then a
cross-encoder to precision-rank within it, or vice versa, depending on
whether redundancy or precision is the bigger problem for a given corpus.
"""

from __future__ import annotations

import logging
from typing import List

import numpy as np

logger = logging.getLogger(__name__)


class CrossEncoderReranker:
    def __init__(
        self,
        model_name: str = "BAAI/bge-reranker-large",
        device: str = "cpu",
        batch_size: int = 16,
    ):
        from sentence_transformers import CrossEncoder

        logger.info("Loading reranker model %s on %s", model_name, device)
        self.model = CrossEncoder(model_name, device=device)
        self.batch_size = batch_size

    def rerank(self, query: str, candidates: List[dict], top_k: int) -> List[dict]:
        """
        candidates: list of dicts each containing at least a "text" key
        (as produced by ChromaVectorStore.query).
        Returns the same dicts, augmented with "rerank_score", sorted
        descending, truncated to top_k.
        """
        if not candidates:
            return []

        pairs = [(query, c["text"]) for c in candidates]
        scores = self.model.predict(pairs, batch_size=self.batch_size)

        for c, s in zip(candidates, scores):
            c["rerank_score"] = float(s)

        ranked = sorted(candidates, key=lambda c: c["rerank_score"], reverse=True)
        return ranked[:top_k]


class MMRReranker:
    """
    Diversity-aware reranker using Maximal Marginal Relevance.

    At each step, picks the candidate maximizing:
        lam * relevance(c) - (1 - lam) * max_similarity(c, already_selected)

    lam=1.0 reduces to plain relevance ranking (no diversity pressure).
    lam=0.0 ignores relevance entirely and just maximizes spread.
    lam=0.5-0.7 is a reasonable default for most corpora.

    Requires each candidate dict to carry an "embedding" key (a unit-norm
    vector) in addition to "text" -- ask ChromaVectorStore.query(...,
    include_embeddings=True) to get this.
    """

    def __init__(self, lam: float = 0.6):
        self.lam = lam

    def rerank(self, query_embedding: np.ndarray, candidates: List[dict], top_k: int) -> List[dict]:
        if not candidates:
            return []
        if any("embedding" not in c for c in candidates):
            raise ValueError(
                "MMRReranker requires candidate embeddings. Call "
                "vector_store.query(..., include_embeddings=True)."
            )

        embeddings = {id(c): np.asarray(c["embedding"]) for c in candidates}
        relevance = {id(c): float(np.dot(query_embedding, embeddings[id(c)])) for c in candidates}

        selected: List[dict] = []
        remaining = list(candidates)

        while remaining and len(selected) < top_k:
            def mmr_score(c):
                if not selected:
                    max_sim = 0.0
                else:
                    max_sim = max(
                        float(np.dot(embeddings[id(c)], embeddings[id(s)])) for s in selected
                    )
                return self.lam * relevance[id(c)] - (1 - self.lam) * max_sim

            best = max(remaining, key=mmr_score)
            best["mmr_score"] = mmr_score(best)
            selected.append(best)
            remaining.remove(best)

        return selected
