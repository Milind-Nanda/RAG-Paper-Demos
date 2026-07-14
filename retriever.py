"""
Orchestrates a single query end-to-end:
  query -> embed -> vector search (top_k_retrieve) -> rerank -> top_k_rerank
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

from embeddings import BGEEmbedder
from reranker import CrossEncoderReranker
from vector_store import ChromaVectorStore


@dataclass
class RetrievedChunk:
    chunk_id: str
    doc_id: str
    text: str
    vector_score: float
    rerank_score: Optional[float]
    rank: int


class RAGRetriever:
    def __init__(
        self,
        embedder: BGEEmbedder,
        vector_store: ChromaVectorStore,
        reranker: Optional[CrossEncoderReranker] = None,
        top_k_retrieve: int = 20,
        top_k_rerank: int = 5,
    ):
        self.embedder = embedder
        self.vector_store = vector_store
        self.reranker = reranker
        self.top_k_retrieve = top_k_retrieve
        self.top_k_rerank = top_k_rerank

    def retrieve(self, query: str, use_reranker: bool = True) -> List[RetrievedChunk]:
        query_emb = self.embedder.embed_query(query)
        candidates = self.vector_store.query(query_emb, top_k=self.top_k_retrieve)

        if use_reranker and self.reranker is not None:
            ranked = self.reranker.rerank(query, candidates, top_k=self.top_k_rerank)
        else:
            ranked = candidates[: self.top_k_rerank]
            for c in ranked:
                c.setdefault("rerank_score", None)

        return [
            RetrievedChunk(
                chunk_id=c["chunk_id"],
                doc_id=c["metadata"].get("doc_id", ""),
                text=c["text"],
                vector_score=c["vector_score"],
                rerank_score=c.get("rerank_score"),
                rank=i + 1,
            )
            for i, c in enumerate(ranked)
        ]
