"""
Cross-encoder reranking stage.

Vector search (bi-encoder) is fast but scores query and passage
independently, which caps precision. A cross-encoder jointly attends over
(query, passage) pairs and is far more accurate at judging true relevance,
so we use it to re-score and re-order the top-N candidates returned by the
vector store before truncating to the final top-K shown to the user.
"""

from __future__ import annotations

import logging
from typing import List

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
