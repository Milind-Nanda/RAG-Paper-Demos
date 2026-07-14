"""
Embedding wrapper around BAAI/bge-large-en-v1.5 via sentence-transformers.

Important BGE-specific detail: the model was fine-tuned so that QUERIES are
prefixed with an instruction string ("Represent this sentence for searching
relevant passages: ") while PASSAGES (the chunks being indexed) are embedded
as-is. Getting this asymmetry wrong is one of the most common silent bugs
in BGE-based retrieval pipelines, so it is made explicit here via two
separate methods.
"""

from __future__ import annotations

import logging
from typing import List

import numpy as np

logger = logging.getLogger(__name__)


class BGEEmbedder:
    def __init__(
        self,
        model_name: str = "BAAI/bge-large-en-v1.5",
        device: str = "cpu",
        batch_size: int = 32,
        query_instruction: str = "Represent this sentence for searching relevant passages: ",
    ):
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self.batch_size = batch_size
        self.query_instruction = query_instruction
        logger.info("Loading embedding model %s on %s", model_name, device)
        self.model = SentenceTransformer(model_name, device=device)

    def embed_passages(self, texts: List[str]) -> np.ndarray:
        """Embed document chunks. No instruction prefix for BGE passages."""
        return self.model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=True,   # BGE similarity assumes cosine / normalized dot product
            convert_to_numpy=True,
            show_progress_bar=len(texts) > 50,
        )

    def embed_queries(self, texts: List[str]) -> np.ndarray:
        """Embed search queries, with the BGE instruction prefix applied."""
        prefixed = [self.query_instruction + t for t in texts]
        return self.model.encode(
            prefixed,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed_queries([text])[0]
