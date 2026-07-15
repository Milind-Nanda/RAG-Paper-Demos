"""
Misconception 1b: "A high cosine similarity score guarantees relevant
retrieval."

This example shows a common retrieval failure mode: cosine similarity is
driven by topical/lexical overlap, not by logical relevance -- including
polarity (does X / does X NOT), scope (which patient subgroup), or
specificity (the exact condition asked about). A chunk can share almost
all the same vocabulary as the query and still be the wrong -- or even
contradictory -- answer, while the chunk that actually answers the
question correctly can rank lower because it's phrased differently.

Requires BAAI/bge-large-en-v1.5 to be downloaded (see main README).
Run: python illustrations/01b_negation_and_scope.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from embeddings import BGEEmbedder


def run():
    query = "Does metformin cause lactic acidosis in patients with normal kidney function?"

    chunks = {
        # Topically very close (shares "metformin", "lactic acidosis") but
        # answers a DIFFERENT question -- the renal-impairment case, not
        # normal renal function. Likely to score high due to lexical overlap.
        "chunk_A": (
            "Metformin is associated with an increased risk of lactic "
            "acidosis in patients with renal impairment, and is generally "
            "contraindicated when eGFR falls below 30 mL/min/1.73m2."
        ),

        # The actual correct answer to the query as asked, but phrased with
        # different vocabulary (no direct co-occurrence of "lactic acidosis"
        # and "normal kidney function" in one tight clause) -- may score
        # lower despite being the right chunk.
        "chunk_B": (
            "In patients with preserved renal function, the incidence of "
            "metformin-associated lactic acidosis is extremely low, and "
            "current guidelines do not restrict its use on this basis."
        ),

        # Topically adjacent (metformin, mechanism) but doesn't address the
        # question at all.
        "chunk_C": (
            "Metformin lowers blood glucose primarily by reducing hepatic "
            "glucose production and improving peripheral insulin "
            "sensitivity."
        ),

        # Mentions lactic acidosis and a different drug class -- topical
        # overlap on the "adverse event" side, irrelevant to metformin.
        "chunk_D": (
            "Lactic acidosis has also been reported with other "
            "biguanides and, more rarely, with prolonged metformin use "
            "combined with excessive alcohol intake."
        ),

        # High lexical overlap with the query terms but about a completely
        # different drug -- illustrates that shared surface vocabulary
        # (kidney, normal function) can inflate similarity without any
        # relevance.
        "chunk_E": (
            "Ibuprofen dosing does not typically require adjustment in "
            "patients with normal kidney function, though caution is "
            "advised with long-term use."
        ),

        # General contraindications list, superficially relevant because it
        # is about metformin safety, but doesn't isolate the specific
        # sub-question being asked.
        "chunk_F": (
            "Contraindications to metformin include severe renal or "
            "hepatic impairment, acute heart failure, and conditions "
            "predisposing to tissue hypoxia."
        ),
    }

    embedder = BGEEmbedder()  # uses config.py defaults: BAAI/bge-large-en-v1.5, cpu
    query_emb = embedder.embed_query(query)
    chunk_embs = embedder.embed_passages(list(chunks.values()))

    scores = {cid: float(query_emb @ emb) for cid, emb in zip(chunks.keys(), chunk_embs)}
    ranked = sorted(scores, key=lambda c: -scores[c])

    print(f"Query: {query}\n")
    print("BGE cosine similarity scores:")
    for cid in ranked:
        print(f"  {cid}: {scores[cid]:.4f}   ({chunks[cid][:70]}...)")

    top_k = 2
    retrieved = ranked[:top_k]
    print(f"\nTop-{top_k} chunks a naive cosine-similarity retriever would return: {retrieved}")

    return scores


if __name__ == "__main__":
    run()