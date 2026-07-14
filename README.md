# RAG Pipeline: Chunking → BGE Embedding → ChromaDB → Reranking → Evaluation

A production-style, dependency-light RAG retrieval pipeline. No LangChain/LlamaIndex —
every stage is a small, testable module so you can see and modify exactly what's happening.

## Architecture

```
sample_data/*.txt
       │
       ▼
data_loader.py      → Document(doc_id, source, text)
       │
       ▼
chunking.py          → recursive splitter, ~500 chars, 75 char overlap, deterministic chunk_ids
       │
       ▼
embeddings.py         → BAAI/bge-large-en-v1.5 (sentence-transformers)
       │                 passages: raw text | queries: instruction-prefixed
       ▼
vector_store.py       → ChromaDB PersistentClient, cosine similarity, local on-disk index
       │
       ▼
retriever.py          → vector search (top_k_retrieve=20)
       │
       ▼
reranker.py            → BAAI/bge-reranker-large cross-encoder → top_k_rerank=5
       │
       ▼
metrics.py + ground_truth.py → precision/recall/hit-rate/NDCG@k, MRR vs. labeled queries
```

## Files

| File | Responsibility |
|---|---|
| `config.py` | All tunables in one dataclass (chunk size, models, top_k, etc.) |
| `data_loader.py` | Reads `.txt` / `.md` / `.pdf` from a folder into `Document`s |
| `chunking.py` | Recursive character splitter with overlap, no external deps |
| `embeddings.py` | BGE embedding wrapper (handles the query-instruction asymmetry) |
| `vector_store.py` | ChromaDB persistence, indexing, querying |
| `reranker.py` | Cross-encoder reranking of vector-search candidates |
| `retriever.py` | Orchestrates embed → search → rerank into one call |
| `ground_truth.py` | Schema + loader/saver + a sample labeled query set |
| `metrics.py` | Precision@k, Recall@k, Hit Rate@k, NDCG@k, MRR — pure functions |
| `pipeline.py` | CLI entry point wiring all stages together |
| `sample_data/` | 5 short reference documents (biology, ML, climate) for a runnable demo |
| `ground_truth_sample.json` | 5 hand-labeled queries with graded (0–3) doc-level relevance |

## Setup

```bash
pip install -r requirements.txt
```

Note: `BAAI/bge-large-en-v1.5` and `BAAI/bge-reranker-large` are downloaded from
Hugging Face on first run (~1.3GB and ~1.1GB respectively) and cached locally afterward.

## Usage

**Full pipeline** — index `sample_data/`, run all 5 ground-truth queries through
retrieval + reranking, print and save aggregate metrics:

```bash
python pipeline.py
```

**Point at your own corpus** — edit `config.py`'s `docs_dir`, or:

```python
from config import CONFIG
CONFIG.docs_dir = Path("/path/to/your/docs")
```

**Ad-hoc single query** (no evaluation, just see ranked results):

```bash
python pipeline.py --query "How does gradient descent work?"
```

**Re-run evaluation without re-indexing** (index already built):

```bash
python pipeline.py --skip-index
```

**Compare with/without reranking** — measure the reranker's actual lift:

```bash
python pipeline.py --no-rerank   # baseline: vector search only
python pipeline.py               # with cross-encoder reranking
```

Diff the `aggregate` block in `eval_results.json` between the two runs.

## Building your own ground truth

Relevance is labeled at the **document level**, not the chunk level — chunk-level
labels break every time you change `chunk_size`/`chunk_overlap`, while document-level
labels ("is this source relevant to this query, and how relevant") are stable and much
easier for a human to annotate. At eval time, a retrieved chunk is scored using the
relevance grade of the document it came from.

```python
from ground_truth import GroundTruthQuery, save_ground_truth
from pathlib import Path

queries = [
    GroundTruthQuery(
        query_id="q1",
        query="What is your return policy for damaged items?",
        relevant_doc_ids={"returns_policy": 3, "shipping_faq": 1},  # 0-3 graded relevance
    ),
    # ... aim for 20-50+ queries covering your real usage distribution
]
save_ground_truth(queries, Path("ground_truth_sample.json"))
```

For a real deployment, mine these queries from production logs (if available) and have
a subject-matter expert grade which documents are actually relevant — don't just write
queries that you already know match a document, or you'll overestimate recall.

## Design notes / production considerations

- **BGE query prefix**: BGE models are fine-tuned so *queries* need the instruction
  `"Represent this sentence for searching relevant passages: "` prepended, but *passages*
  do not. Mixing this up is a common and silent bug — `embeddings.py` exposes distinct
  `embed_queries()` / `embed_passages()` methods so it can't be gotten wrong by accident.
- **Cosine space**: the Chroma collection is created with `hnsw:space: cosine` to match
  BGE's normalized-embedding training objective (`normalize_embeddings=True` in the encoder).
- **Two-stage retrieval**: vector search over-fetches (`top_k_retrieve=20`) so the
  cross-encoder reranker has a wide enough candidate pool to meaningfully improve
  precision when it truncates to `top_k_rerank=5`.
- **Deterministic chunk IDs** (`{doc_id}_{chunk_index}`) make re-indexing idempotent
  and let you reference specific chunks reproducibly if you ever do want chunk-level QA.
- **Batching** is used throughout (embedding, Chroma `add`) to keep memory bounded on
  large corpora.

## Extending

- Swap `BAAI/bge-large-en-v1.5` for `BAAI/bge-base-en-v1.5` (faster, smaller) or
  `BAAI/bge-m3` (multilingual) by changing one line in `config.py`.
- Add hybrid search (BM25 + vector) by fusing scores in `retriever.py` before reranking.
- Add a `--device cuda` path in `config.py` if a GPU is available — both the embedder
  and reranker already accept a `device` argument.
