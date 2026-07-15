"""
Thin wrapper around a local, persistent ChromaDB collection.

We store pre-computed embeddings ourselves (rather than letting Chroma call
an embedding function internally) so that the exact same BGEEmbedder
instance/config is used for both indexing and querying -- avoiding a class
of bugs where index-time and query-time embeddings silently diverge.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Sequence

import numpy as np

logger = logging.getLogger(__name__)


class ChromaVectorStore:
    def __init__(self, persist_dir: Path, collection_name: str):
        import chromadb

        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(path=str(self.persist_dir))
        # cosine distance matches BGE's normalized-embedding training objective
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def reset(self):
        """Drop and recreate the collection -- useful for a clean re-index."""
        name = self.collection.name
        metadata = self.collection.metadata
        self.client.delete_collection(name)
        self.collection = self.client.get_or_create_collection(name=name, metadata=metadata)

    def add(
        self,
        ids: Sequence[str],
        embeddings: np.ndarray,
        documents: Sequence[str],
        metadatas: Sequence[dict],
        batch_size: int = 256,
    ):
        n = len(ids)
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            self.collection.add(
                ids=list(ids[start:end]),
                embeddings=embeddings[start:end].tolist(),
                documents=list(documents[start:end]),
                metadatas=list(metadatas[start:end]),
            )
        logger.info("Indexed %d chunks into collection '%s'", n, self.collection.name)

    def query(
        self,
        query_embedding: np.ndarray,
        top_k: int,
        where: dict | None = None,
        include_embeddings: bool = False,
    ) -> List[dict]:
        """
        where: a Chroma metadata filter, e.g. {"tenant_id": "acme-corp"} or
        {"$and": [{"tenant_id": "acme-corp"}, {"status": "current"}]}. This
        is applied as a mandatory pre-filter *before* similarity ranking --
        excluded chunks never receive a similarity score, exactly like the
        production ACL/tenant/date/doc-type filtering pattern described in
        the "Metadata Filtering" section of the whitepaper. See
        illustrations/10_metadata_filtering.py for a runnable walkthrough.

        include_embeddings: set True when the caller needs the raw vectors
        back (e.g. MMRReranker), not just text/metadata/score.
        """
        include = ["documents", "metadatas", "distances"]
        if include_embeddings:
            include.append("embeddings")

        result = self.collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=top_k,
            where=where,
            include=include,
        )
        out = []
        for i in range(len(result["ids"][0])):
            distance = result["distances"][0][i]
            item = {
                "chunk_id": result["ids"][0][i],
                "text": result["documents"][0][i],
                "metadata": result["metadatas"][0][i],
                # Chroma returns cosine *distance*; convert to a similarity score in [~0,1]
                "vector_score": 1 - distance,
            }
            if include_embeddings:
                item["embedding"] = result["embeddings"][0][i]
            out.append(item)
        return out

    def count(self) -> int:
        return self.collection.count()
