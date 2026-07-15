# Whitepaper Illustrations

Each script here illustrates a code example from *Beyond Cosine Similarity: Retrieval
Techniques, Misconceptions, and Practical Design Considerations for
Enterprise RAG Systems*, wired into this repo's sample pipeline.
(`BGEEmbedder`, `ChromaVectorStore`, `chunking.py`, `reranker.py`, etc.)

Two scripts need the real `BAAI/bge-large-en-v1.5` model downloaded (see the
main README) to run; everything else runs immediately with no model
download, since it's demonstrating an ANN-index, BM25, graph-traversal, or
metrics property that doesn't depend on any specific embedding model.

| # | Script | Whitepaper section | Needs BGE download? |
|---|---|---|---|---|
| 01 | `cosine_similarity_limits.py` | Misconception 1 | Yes |
| 02 | `ann_recall_degradation.py` | Misconception 2 | No |
| 03 | `embedding_fact_blindness.py` | Misconception 3 | Yes |
| 04 | `chunk_size_dilution.py` | Misconception 4 | Yes |
| 05 | `topic_averaging_dilution.py` | Misconception 4 (mechanism) | No |
| 06 | `mmr_diversity_vs_topk.py` | Misconception 5 | No |
| 07 | `bm25_exact_match.py` | BM25 and Lexical Retrieval | No |
| 08 | `hybrid_fusion.py` | Hybrid Retrieval | Yes (dense half) |
| 09 | `knowledge_graph_traversal.py` | Knowledge Graph Retrieval | No |
| 10 | `metadata_filtering.py` | Metadata Filtering | No |
| 11 | `chunking_strategies.py` | Chunking Strategies | Semantic chunker needs it; others don't |
| 12 | `late_interaction_colbert.py` | Late Interaction Retrieval | No |
| 13 | `llm_reranking.py` | LLM-Based Reranking | No (needs `ANTHROPIC_API_KEY`) |
| 14 | `retrieval_metrics_validation.py` | Retrieval Evaluation | No |


## Substituted / new examples

Two scripts intentionally deviate from the whitepaper's example because a
more illustrative version was available once real components were wired in:


## Running

```bash
# No-download demos (run immediately):
python illustrations/02_ann_recall_degradation.py
python illustrations/05_topic_averaging_dilution.py
python illustrations/06_mmr_diversity_vs_topk.py
python illustrations/07_bm25_exact_match.py
python illustrations/09_knowledge_graph_traversal.py
python illustrations/10_metadata_filtering.py
python illustrations/12_late_interaction_colbert.py
python illustrations/14_retrieval_metrics_validation.py

# Needs BAAI/bge-large-en-v1.5 downloaded (see main README setup):
python illustrations/01_cosine_similarity_limits.py
python illustrations/03_embedding_fact_blindness.py
python illustrations/04_chunk_size_dilution.py
python illustrations/08_hybrid_fusion.py
python illustrations/11_chunking_strategies.py   # semantic chunker step only

# Needs ANTHROPIC_API_KEY set:
python illustrations/13_llm_reranking.py
```