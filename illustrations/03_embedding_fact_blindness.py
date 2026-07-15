"""
Misconception 3: "Embeddings understand facts."

Requires BAAI/bge-large-en-v1.5 to be downloaded (see main README).
Run: python illustrations/03_embedding_fact_blindness.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from embeddings import BGEEmbedder


def run():
    chunk = (
        "Compound X was approved by the European Medicines Agency (EMA) in 2018 "
        "following a favorable safety review, but was rejected by the U.S. Food "
        "and Drug Administration (FDA) in 2020 over unresolved manufacturing concerns."
    )
    queries = {
        "Q1": "Was Compound X approved by the EMA?",
        "Q2": "Was Compound X approved by the FDA?",
    }

    embedder = BGEEmbedder()
    chunk_emb = embedder.embed_passages([chunk])[0]

    threshold = 0.80
    print(f"Chunk: {chunk}\n")
    for qid, text in queries.items():
        query_emb = embedder.embed_query(text)
        score = float(query_emb @ chunk_emb)
        retrieved = score >= threshold
        print(f"{qid} ({text!r}): cos={score:.4f}, retrieved={retrieved}")



if __name__ == "__main__":
    run()
