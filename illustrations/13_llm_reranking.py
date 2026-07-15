"""
LLM-Based Reranking.

Run: ANTHROPIC_API_KEY=sk-... python illustrations/13_llm_reranking.py
"""

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from chunking import chunk_documents
from data_loader import load_documents

DEFAULT_MODEL = os.environ.get("ANTHROPIC_MODEL", "claude-haiku-4-5-20251001")


def build_listwise_rerank_prompt(query: str, candidates: list[str]) -> str:
    numbered = "\n".join(f"[{i}] {c}" for i, c in enumerate(candidates))
    return f"""You are reranking search results for relevance to a query.

Query: {query}

Candidates:
{numbered}

Return a JSON array of candidate indices ordered from most to least
relevant to the query. Return ONLY the JSON array, nothing else."""


def get_real_candidates(query_doc_ids: list[str]) -> list[str]:
    """
    Pull real chunk text from this repo's actual sample_data/ corpus rather
    than fabricating candidate strings. query_doc_ids picks which document's
    first chunk to include, in the order given -- callers control which
    chunk plays "specific answer," "generic/adjacent," and "distractor."
    """
    repo_root = Path(__file__).resolve().parent.parent
    docs = load_documents(repo_root / "sample_data")
    chunks = chunk_documents(docs, chunk_size=350, chunk_overlap=40, min_chunk_size=50)
    by_doc = {}
    for c in chunks:
        by_doc.setdefault(c.doc_id, []).append(c.text)

    candidates = []
    for doc_id in query_doc_ids:
        # first chunk of each doc is normally the topic-introducing sentence(s)
        candidates.append(by_doc[doc_id][0])
    return candidates


def run():
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        print(
            "ANTHROPIC_API_KEY is not set. This demo makes a real API call "
            "(unlike the whitepaper's commented-out stand-in), so it needs "
            "a real key. Set it and re-run:\n"
            "  export ANTHROPIC_API_KEY=sk-...\n"
            "  python illustrations/13_llm_reranking.py"
        )
        return None

    from anthropic import Anthropic

    query = "How are a neural network's weights updated during training?"
    # [0] neural_networks: specific -- the actual backprop/weight-update mechanism
    # [1] machine_learning_basics: topically adjacent -- discusses gradient
    #     descent and loss in general, without being specific to *neural
    #     network weights* the way [0] is
    # [2] photosynthesis, [3] climate_change: outright distractors from
    #     unrelated documents in the same real corpus
    candidates = get_real_candidates(
        ["neural_networks", "machine_learning_basics", "photosynthesis", "climate_change"]
    )

    prompt = build_listwise_rerank_prompt(query, candidates)
    print(f"Query: {query}\n")
    print("Candidates (from this repo's real indexed corpus):")
    for i, c in enumerate(candidates):
        print(f"  [{i}] {c[:90]}...")

    client = Anthropic(api_key=api_key)
    response = client.messages.create(
        model=DEFAULT_MODEL,
        max_tokens=100,
        messages=[{"role": "user", "content": prompt}],
    )
    raw_text = "".join(block.text for block in response.content if block.type == "text")

    try:
        ranked_indices = json.loads(raw_text.strip())
    except json.JSONDecodeError:
        print(f"\nModel did not return clean JSON, got: {raw_text!r}")
        return None

    print(f"\nReranked order (model: {DEFAULT_MODEL}): {ranked_indices}")
    for idx in ranked_indices:
        print(f"  [{idx}] {candidates[idx][:90]}...")

    return ranked_indices


if __name__ == "__main__":
    run()
