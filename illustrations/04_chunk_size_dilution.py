"""
Misconception 4: "Larger chunks improve retrieval quality" 

Uses this repo's actual production chunker (chunking.chunk_document) at
three chunk_size settings and BGE embeddings.

Requires BAAI/bge-large-en-v1.5 to be downloaded (see main README).
Run: python illustrations/04_chunk_size_dilution.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from chunking import chunk_document
from data_loader import load_documents
from embeddings import BGEEmbedder


def run():
    docs = load_documents(Path(__file__).resolve().parent.parent / "sample_data")
    doc = next(d for d in docs if d.doc_id == "neural_networks")

    query = "How does the backpropagation algorithm compute weight gradients?"
    embedder = BGEEmbedder()
    query_emb = embedder.embed_query(query)

    print(f"Document: {doc.doc_id} ({len(doc.text)} chars)")
    print(f"Query: {query}\n")

    # Small chunk_size: focused, single-topic chunks -- the backprop
    # explanation should land in its own chunk, undiluted by the general
    # network-architecture material earlier in the document.
    # Large chunk_size: the whole document (or most of it) becomes one
    # chunk, forcing backprop and general architecture into the same
    # pooled embedding.
    for chunk_size, label in [(220, "small (focused)"), (700, "medium"), (2000, "large (whole doc)")]:
        chunks = chunk_document(doc, chunk_size=chunk_size, chunk_overlap=30, min_chunk_size=50)
        chunk_embs = embedder.embed_passages([c.text for c in chunks])
        scores = [float(query_emb @ e) for e in chunk_embs]
        best_idx = max(range(len(scores)), key=lambda i: scores[i])

        print(f"chunk_size={chunk_size} ({label}): {len(chunks)} chunk(s) produced")
        print(f"  best-matching chunk score: {scores[best_idx]:.4f}")
        print(f"  best-matching chunk length: {len(chunks[best_idx].text)} chars")
        print(f"  best-matching chunk preview: {chunks[best_idx].text[:100]!r}...\n")


if __name__ == "__main__":
    run()
