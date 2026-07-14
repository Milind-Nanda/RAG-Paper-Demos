"""
End-to-end RAG pipeline entry point.

Stages:
  1. Load documents from a folder
  2. Chunk documents
  3. Embed chunks with BGE-large-en-v1.5
  4. Index embeddings + chunks into a local persistent ChromaDB collection
  5. For each ground-truth query: embed -> vector search -> rerank
  6. Compute retrieval metrics (precision/recall/hit-rate/NDCG/MRR) against
     the ground-truth relevance judgments and print + save a report

Usage:
    python pipeline.py                     # full run: index + retrieve + evaluate
    python pipeline.py --skip-index        # reuse an existing Chroma collection
    python pipeline.py --query "some question"   # ad-hoc single-query retrieval, no eval
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

from config import CONFIG
from chunking import chunk_documents
from data_loader import load_documents
from embeddings import BGEEmbedder
from ground_truth import build_sample_ground_truth, load_ground_truth, save_ground_truth
from metrics import aggregate_metrics, evaluate_single_query
from reranker import CrossEncoderReranker
from retriever import RAGRetriever
from vector_store import ChromaVectorStore

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("pipeline")


def build_index(embedder: BGEEmbedder, store: ChromaVectorStore) -> int:
    """Stages 1-4: load, chunk, embed, index. Returns number of chunks indexed."""
    documents = load_documents(CONFIG.docs_dir)
    if not documents:
        raise RuntimeError(f"No documents found in {CONFIG.docs_dir}")

    chunks = chunk_documents(
        documents,
        chunk_size=CONFIG.chunk_size,
        chunk_overlap=CONFIG.chunk_overlap,
        min_chunk_size=CONFIG.min_chunk_size,
    )
    logger.info("Chunked %d documents into %d chunks", len(documents), len(chunks))

    texts = [c.text for c in chunks]
    t0 = time.time()
    embeddings = embedder.embed_passages(texts)
    logger.info("Embedded %d chunks in %.1fs", len(texts), time.time() - t0)

    store.reset()
    store.add(
        ids=[c.chunk_id for c in chunks],
        embeddings=embeddings,
        documents=texts,
        metadatas=[c.metadata for c in chunks],
    )
    return len(chunks)


def run_single_query(retriever: RAGRetriever, query: str):
    results = retriever.retrieve(query)
    print(f"\nQuery: {query}\n" + "-" * 60)
    for r in results:
        print(f"[rank {r.rank}] doc={r.doc_id}  chunk={r.chunk_id}")
        print(f"  vector_score={r.vector_score:.4f}  rerank_score={r.rerank_score}")
        preview = r.text[:200].replace("\n", " ")
        print(f"  text: {preview}...\n")


def run_evaluation(retriever: RAGRetriever):
    if not CONFIG.ground_truth_path.exists():
        logger.info("No ground truth file found at %s -- generating sample set", CONFIG.ground_truth_path)
        save_ground_truth(build_sample_ground_truth(), CONFIG.ground_truth_path)

    gt_queries = load_ground_truth(CONFIG.ground_truth_path)
    logger.info("Evaluating against %d ground-truth queries", len(gt_queries))

    per_query_results = []
    per_query_metrics = []

    for gt in gt_queries:
        retrieved = retriever.retrieve(gt.query)
        # Deduplicate to doc-level ranking: first occurrence rank of each doc_id,
        # since ground truth is labeled at the document level (see ground_truth.py).
        ranked_doc_ids = []
        for r in retrieved:
            if r.doc_id not in ranked_doc_ids:
                ranked_doc_ids.append(r.doc_id)

        metrics = evaluate_single_query(ranked_doc_ids, gt.relevant_doc_ids, list(CONFIG.eval_k_values))
        per_query_metrics.append(metrics)

        per_query_results.append(
            {
                "query_id": gt.query_id,
                "query": gt.query,
                "retrieved_doc_ids_ranked": ranked_doc_ids,
                "relevant_doc_ids": gt.relevant_doc_ids,
                "metrics": metrics,
                "retrieved_chunks": [
                    {"rank": r.rank, "chunk_id": r.chunk_id, "doc_id": r.doc_id,
                     "vector_score": r.vector_score, "rerank_score": r.rerank_score}
                    for r in retrieved
                ],
            }
        )

    overall = aggregate_metrics(per_query_metrics)

    report = {"per_query": per_query_results, "aggregate": overall}
    CONFIG.results_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n" + "=" * 60)
    print("RETRIEVAL EVALUATION -- AGGREGATE METRICS")
    print("=" * 60)
    for key, value in overall.items():
        print(f"{key:20s}: {value:.4f}")
    print(f"\nFull report saved to {CONFIG.results_path}")


def main():
    parser = argparse.ArgumentParser(description="Run the RAG pipeline")
    parser.add_argument("--skip-index", action="store_true", help="Reuse existing Chroma collection")
    parser.add_argument("--no-rerank", action="store_true", help="Disable the reranking stage")
    parser.add_argument("--query", type=str, default=None, help="Run a single ad-hoc query instead of full evaluation")
    args = parser.parse_args()

    embedder = BGEEmbedder(
        model_name=CONFIG.embedding_model,
        device=CONFIG.embedding_device,
        batch_size=CONFIG.embedding_batch_size,
        query_instruction=CONFIG.query_instruction,
    )
    store = ChromaVectorStore(CONFIG.persist_dir, CONFIG.collection_name)

    if not args.skip_index or store.count() == 0:
        build_index(embedder, store)
    else:
        logger.info("Skipping indexing; reusing existing collection with %d chunks", store.count())

    reranker = None if args.no_rerank else CrossEncoderReranker(
        model_name=CONFIG.reranker_model,
        device=CONFIG.reranker_device,
        batch_size=CONFIG.reranker_batch_size,
    )

    retriever = RAGRetriever(
        embedder=embedder,
        vector_store=store,
        reranker=reranker,
        top_k_retrieve=CONFIG.top_k_retrieve,
        top_k_rerank=CONFIG.top_k_rerank,
    )

    if args.query:
        run_single_query(retriever, args.query)
    else:
        run_evaluation(retriever)


if __name__ == "__main__":
    main()
