"""
Central configuration for the RAG pipeline.
Keeping every tunable in one place makes the pipeline easy to reproduce
and to sweep over (chunk size, top_k, models, etc.) during evaluation.
"""

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Config:
    # ---- Paths -----------------------------------------------------------
    docs_dir: Path = Path("sample_data")
    persist_dir: Path = Path("chroma_db")
    collection_name: str = "rag_chunks"
    ground_truth_path: Path = Path("ground_truth_sample.json")
    results_path: Path = Path("eval_results.json")

    # ---- Chunking ----------------------------------------------------------
    chunk_size: int = 500          # target characters per chunk
    chunk_overlap: int = 75        # characters of overlap between chunks
    min_chunk_size: int = 50       # discard fragments smaller than this

    # ---- Embedding ---------------------------------------------------------
    embedding_model: str = "BAAI/bge-large-en-v1.5"
    embedding_batch_size: int = 32
    embedding_device: str = "cpu"  # set to "cuda" if a GPU is available
    # BGE models are trained with an instruction prefix on the QUERY side only.
    query_instruction: str = "Represent this sentence for searching relevant passages: "

    # ---- Retrieval -----------------------------------------------------------
    top_k_retrieve: int = 20       # candidates pulled from the vector store
    top_k_rerank: int = 5          # final results returned after reranking

    # ---- Reranking -----------------------------------------------------------
    reranker_model: str = "BAAI/bge-reranker-large"
    reranker_batch_size: int = 16
    reranker_device: str = "cpu"

    # ---- Evaluation ---------------------------------------------------------
    eval_k_values: tuple = field(default_factory=lambda: (1, 3, 5, 10))


CONFIG = Config()
