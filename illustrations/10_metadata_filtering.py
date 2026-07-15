"""
Metadata Filtering.

Run: python illustrations/10_metadata_filtering.py
"""

import shutil
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from vector_store import ChromaVectorStore


def run():
    tmp_dir = Path(__file__).resolve().parent / "_tmp_metadata_filter_db"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)

    store = ChromaVectorStore(tmp_dir, "metadata_filter_demo")
    store.reset()

    # The same four-chunk scenario from the whitepaper: one current chunk,
    # a superseded version of the same clause, a same-tenant chunk of the
    # wrong doc_type, and a chunk belonging to a different tenant entirely.
    chunks = [
        {
            "chunk_id": "c_8471",
            "text": "Under Section 8.1, VendorCorp is subject to an active export control restriction (ECCN 3A001) effective March 2024.",
            "metadata": {
                "tenant_id": "acme-corp", "doc_type": "executed_contract",
                "effective_date": "2024-03-01", "status": "current",
            },
        },
        {
            "chunk_id": "c_8471_v0",
            "text": "Under the prior agreement, VendorCorp had no export control restrictions attached.",
            "metadata": {
                "tenant_id": "acme-corp", "doc_type": "executed_contract",
                "effective_date": "2021-06-01", "status": "superseded",
            },
        },
        {
            "chunk_id": "c_2290",
            "text": "Project Atlas sources hardware from three approved vendors under a supply chain risk policy.",
            "metadata": {
                "tenant_id": "acme-corp", "doc_type": "policy_memo",
                "effective_date": "2023-01-15", "status": "current",
            },
        },
        {
            "chunk_id": "c_9931",
            "text": "Globex Inc's supplier agreement contains standard indemnification clauses.",
            "metadata": {
                "tenant_id": "globex-inc", "doc_type": "executed_contract",
                "effective_date": "2024-02-01", "status": "current",
            },
        },
    ]

    rng = np.random.default_rng(0)
    embeddings = rng.normal(size=(len(chunks), 384)).astype(np.float32)
    embeddings /= np.linalg.norm(embeddings, axis=1, keepdims=True)

    store.add(
        ids=[c["chunk_id"] for c in chunks],
        embeddings=embeddings,
        documents=[c["text"] for c in chunks],
        metadatas=[c["metadata"] for c in chunks],
    )

    # A mandatory WHERE clause applied natively by Chroma, before any
    # similarity ranking happens. Chunks excluded here never receive a
    # similarity score, regardless of how relevant their text might
    # otherwise appear -- same as the paper's example, but as a real
    # ChromaDB filter instead of a hand-rolled predicate list.
    query_vec = embeddings[0]  # stand-in for encoder.embed_query(...)
    results = store.query(
        query_vec,
        top_k=10,
        where={
            "$and": [
                {"tenant_id": "acme-corp"},
                {"status": "current"},
                {"doc_type": "executed_contract"},
            ]
        },
    )

    print("Chunks eligible for similarity ranking after native Chroma `where` filter:")
    for r in results:
        print(f"  {r['chunk_id']}  (score={r['vector_score']:.4f})")

    eligible_ids = {r["chunk_id"] for r in results}
    assert eligible_ids == {"c_8471"}, f"unexpected filter result: {eligible_ids}"

    print(
        "\nOnly c_8471 is eligible: c_8471_v0 is excluded (superseded), c_9931 "
        "is excluded (wrong tenant), c_2290 is excluded (wrong doc_type). "
        "This happened natively inside ChromaDB's query() call, applied "
        "before the ANN search runs -- not as a separate post-hoc Python "
        "filtering pass."
    )
    shutil.rmtree(tmp_dir)
    return results


if __name__ == "__main__":
    run()
