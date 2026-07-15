"""
Misconception 2: "Vector databases always return the most relevant document."


Run: python illustrations/02_ann_recall_degradation.py
"""

import numpy as np
import hnswlib


def run(seed: int = 7, dim: int = 64, n: int = 20000, n_queries: int = 300):
    np.random.seed(seed)
    data = np.random.randn(n, dim).astype("float32")
    data /= np.linalg.norm(data, axis=1, keepdims=True)

    # Deliberately starved construction parameters -- small M and
    # ef_construction, and a small ef at query time. Production defaults
    # (ef=100, M=16) recover ~0.95-0.98 recall on corpora this size; these
    # numbers exist to make a miss appear quickly in a small demo.
    index = hnswlib.Index(space="cosine", dim=dim)
    index.init_index(max_elements=n, ef_construction=40, M=8)
    index.add_items(data, np.arange(n))
    index.set_ef(12)

    rng = np.random.default_rng(3)
    queries = rng.standard_normal((n_queries, dim)).astype("float32")
    queries /= np.linalg.norm(queries, axis=1, keepdims=True)

    hits, first_miss = 0, None
    for i, q in enumerate(queries):
        true_nn = int(np.argmax(data @ q))               # brute-force ground truth
        approx_id = int(index.knn_query(q, k=1)[0][0][0])  # what the ANN index actually returns
        if approx_id == true_nn:
            hits += 1
        elif first_miss is None:
            first_miss = (i, true_nn, approx_id)

    recall = hits / n_queries
    print(f"Recall@1 over {n_queries} queries: {recall:.3f}")
    print(f"First miss (query_idx, true_nn, hnsw_returned): {first_miss}")
    return recall, first_miss


if __name__ == "__main__":
    run()
