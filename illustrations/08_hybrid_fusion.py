"""
Hybrid Retrieval: fuse dense and sparse candidate lists.

Requires BAAI/bge-large-en-v1.5 to be downloaded (see main README).
Run: python illustrations/08_hybrid_fusion.py
"""

import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from chunking import chunk_documents
from data_loader import load_documents
from embeddings import BGEEmbedder
from hybrid_retriever import HybridRetriever
from lexical_retriever import BM25Index
from vector_store import ChromaVectorStore


def run():
    repo_root = Path(__file__).resolve().parent.parent
    docs = load_documents(repo_root / "sample_data")
    chunks = chunk_documents(docs, chunk_size=500, chunk_overlap=75, min_chunk_size=50)

    embedder = BGEEmbedder()
    embeddings = embedder.embed_passages([c.text for c in chunks])

    tmp_dir = Path(__file__).resolve().parent / "_tmp_hybrid_db"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    store = ChromaVectorStore(tmp_dir, "hybrid_demo")
    store.reset()
    store.add(
        ids=[c.chunk_id for c in chunks],
        embeddings=embeddings,
        documents=[c.text for c in chunks],
        metadatas=[c.metadata for c in chunks],
    )

    bm25_index = BM25Index.build(
        chunk_ids=[c.chunk_id for c in chunks],
        texts=[c.text for c in chunks],
    )

    hybrid = HybridRetriever(embedder, store, bm25_index, dense_top_k=10, sparse_top_k=10)

    query = "What is ATP synthase and how many ATP does the Krebs cycle yield?"
    print(f"Query: {query}\n")

    weighted = hybrid.weighted_fusion(query, alpha=0.5, top_k=3)
    print("Weighted fusion (alpha=0.5):")
    for r in weighted:
        print(f"  {r['chunk_id']}  score={r['hybrid_score']:.4f}")
        print(f"    {r['text'][:100]}...")

    rrf = hybrid.reciprocal_rank_fusion(query, top_k=3)
    print("\nReciprocal Rank Fusion:")
    for r in rrf:
        print(f"  {r['chunk_id']}  score={r['rrf_score']:.4f}")
        print(f"    {r['text'][:100]}...")

    print(
        "\n'ATP synthase' is a specific named enzyme that BM25 can match "
        "exactly, while 'how many ATP does the Krebs cycle yield' is a "
        "paraphrasable question dense retrieval handles well even without "
        "exact wording overlap. Fusing both candidate lists surfaces chunks "
        "that either retriever alone, run in isolation, might rank lower."
    )
    shutil.rmtree(tmp_dir)


if __name__ == "__main__":
    run()
