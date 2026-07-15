"""
Sparse (lexical) retrieval via BM25.

Dense retrieval (embeddings.py + vector_store.py) is blind to exact tokens
that don't carry much aggregate semantic weight: product SKUs, CVE numbers,
error codes, statute references, part numbers. BM25 treats an exact token
match as decisive rather than diluting it into a pooled vector, which is
exactly what those identifiers need. See
illustrations/07_bm25_exact_match.py for a runnable demonstration of the
gap this closes, and illustrations/08_hybrid_fusion.py for combining this
with dense retrieval.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

from rank_bm25 import BM25Okapi

_STOPWORDS = {
    "a", "an", "the", "of", "is", "are", "in", "to", "under", "which", "what",
    "have", "has", "for", "and", "with", "also", "since", "by", "on", "at",
    "from", "that", "this", "it", "as", "be", "was", "were",
}


def tokenize(text: str) -> List[str]:
    cleaned = text.lower().translate(str.maketrans("", "", ",.()?!\"'"))
    return [t for t in cleaned.split() if t not in _STOPWORDS]


@dataclass
class BM25Index:
    chunk_ids: List[str]
    texts: List[str]
    _bm25: BM25Okapi

    @classmethod
    def build(cls, chunk_ids: List[str], texts: List[str]) -> "BM25Index":
        tokenized_corpus = [tokenize(t) for t in texts]
        bm25 = BM25Okapi(tokenized_corpus)
        return cls(chunk_ids=chunk_ids, texts=texts, _bm25=bm25)

    def query(self, query: str, top_k: int) -> List[dict]:
        scores = self._bm25.get_scores(tokenize(query))
        ranked_idx = sorted(range(len(scores)), key=lambda i: -scores[i])[:top_k]
        return [
            {"chunk_id": self.chunk_ids[i], "text": self.texts[i], "sparse_score": float(scores[i])}
            for i in ranked_idx
        ]
