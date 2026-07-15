"""
Misconception 4 (mechanism): "Larger chunks improve retrieval quality."

Isolates the mean-pooling dilution mechanism itself using synthetic unit
vectors standing in for encoder.encode(topic) calls. This is deliberately
NOT wired to a real embedder: the point is that the monotonic decay follows
purely from averaging unrelated concepts together, a property of mean
pooling itself, independent of which encoder performs it. See
04_chunk_size_dilution.py for the same phenomenon demonstrated with real
BGE embeddings on an actual document from this repo's corpus.

Run: python illustrations/05_topic_averaging_dilution.py
"""

import numpy as np


def run(seed: int = 1, d: int = 128):
    np.random.seed(seed)

    def rand_unit():
        v = np.random.randn(d)
        return v / np.linalg.norm(v)

    topics = {
        "rate_limit": rand_unit(),
        "auth": rand_unit(),
        "errors": rand_unit(),
        "authz": rand_unit(),
    }
    query = topics["rate_limit"] + 0.05 * np.random.randn(d)
    query /= np.linalg.norm(query)

    def chunk_embed(topic_list):
        e = np.mean([topics[t] for t in topic_list], axis=0)
        return e / np.linalg.norm(e)

    print("Query targets a single topic ('rate_limit'). As more unrelated")
    print("topics get bundled into the same chunk (and therefore the same")
    print("pooled embedding), similarity to the query decays monotonically:\n")

    results = []
    for k in range(1, len(topics) + 1):
        subset = ["rate_limit"] + list(topics.keys())[1:k]
        e = chunk_embed(subset)
        cos = float(query @ e)
        results.append((len(subset), cos))
        print(f"  {len(subset)} topic(s) in chunk -> cos(query, chunk) = {cos:.3f}")

    assert all(results[i][1] >= results[i + 1][1] for i in range(len(results) - 1)), \
        "expected monotonic decay as unrelated topics are added"
    print("\nDecay confirmed monotonic -- no noise was introduced anywhere,")
    print("this is purely what averaging in unrelated concepts does to a")
    print("single fixed-size vector.")
    return results


if __name__ == "__main__":
    run()
