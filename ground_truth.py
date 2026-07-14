"""
Ground-truth dataset for retrieval evaluation.

Design choice: relevance is labeled at the DOCUMENT level
(`relevant_doc_ids`), not the individual chunk level. In practice,
hand-labeling "is this chunk relevant" is brittle -- it depends on exact
chunk boundaries, which change every time chunk_size/overlap changes.
Labeling "is this document relevant to this query, and how relevant"
is far more stable and is what most production teams actually annotate.

At evaluation time a retrieved chunk is scored using the relevance grade
of the document it came from (`chunk.metadata["doc_id"]`).

Grades are integers on a 0-3 scale (standard for graded relevance / NDCG):
  0 = not relevant
  1 = marginally relevant
  2 = relevant
  3 = highly relevant / exact answer

Schema (JSON):
[
  {
    "query_id": "q1",
    "query": "What is the capital of France?",
    "relevant_doc_ids": {"geography_europe": 3, "world_facts": 1}
  },
  ...
]
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List


@dataclass
class GroundTruthQuery:
    query_id: str
    query: str
    relevant_doc_ids: Dict[str, int] = field(default_factory=dict)  # doc_id -> relevance grade


def save_ground_truth(queries: List[GroundTruthQuery], path: Path):
    payload = [
        {"query_id": q.query_id, "query": q.query, "relevant_doc_ids": q.relevant_doc_ids}
        for q in queries
    ]
    Path(path).write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_ground_truth(path: Path) -> List[GroundTruthQuery]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return [
        GroundTruthQuery(
            query_id=item["query_id"],
            query=item["query"],
            relevant_doc_ids={k: int(v) for k, v in item["relevant_doc_ids"].items()},
        )
        for item in payload
    ]


def build_sample_ground_truth() -> List[GroundTruthQuery]:
    """
    Sample ground-truth set matching the sample_data/ corpus shipped with
    this pipeline. Replace this with real hand-labeled queries for your
    own corpus -- this is only here so the pipeline is runnable out of the box.
    """
    return [
        GroundTruthQuery(
            query_id="q1",
            query="How does photosynthesis convert sunlight into energy?",
            relevant_doc_ids={"photosynthesis": 3, "cellular_respiration": 1},
        ),
        GroundTruthQuery(
            query_id="q2",
            query="What causes climate change and rising global temperatures?",
            relevant_doc_ids={"climate_change": 3},
        ),
        GroundTruthQuery(
            query_id="q3",
            query="How do neural networks learn through backpropagation?",
            relevant_doc_ids={"neural_networks": 3, "machine_learning_basics": 2},
        ),
        GroundTruthQuery(
            query_id="q4",
            query="What is the role of mitochondria in a cell?",
            relevant_doc_ids={"cellular_respiration": 3, "photosynthesis": 1},
        ),
        GroundTruthQuery(
            query_id="q5",
            query="Explain gradient descent and how models are optimized.",
            relevant_doc_ids={"machine_learning_basics": 3, "neural_networks": 2},
        ),
    ]


if __name__ == "__main__":
    out_path = Path("ground_truth_sample.json")
    save_ground_truth(build_sample_ground_truth(), out_path)
    print(f"Wrote sample ground truth to {out_path}")
