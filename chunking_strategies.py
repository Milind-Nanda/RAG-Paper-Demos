"""
Alternate chunking strategies, kept separate from chunking.py (the
pipeline's production default: recursive chunking).

chunking.py's recursive splitter is a good general-purpose default, but the
whitepaper's "Chunking Strategies" section covers a spectrum of tradeoffs
worth being able to reproduce and compare directly. This module implements
the other four:

- FixedSizeChunker: naive, structure-blind, N-character windows. Included
  specifically so it can be compared *against* the recursive chunker on the
  same document to show what structure-awareness actually buys you.
- SemanticChunker: splits where consecutive-sentence embedding similarity
  drops below a threshold (a real topic-shift detector, using the same
  BGEEmbedder as the rest of the pipeline), rather than at a fixed size.
- ParentChildChunker: indexes small, high-precision "child" chunks but
  returns their larger "parent" chunk for generation context.
- HierarchicalChunker: builds a document-level summary layer so a query can
  narrow to a subset of documents before fine-grained chunk retrieval runs.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable, List, Optional

import numpy as np

from data_loader import Document


# --------------------------------------------------------------------------
# Fixed-size chunking (naive baseline)
# --------------------------------------------------------------------------

class FixedSizeChunker:
    """Splits purely on character count, with no awareness of sentence,
    paragraph, or any other structure. Chunk boundaries can fall mid-word,
    mid-sentence, or mid-table-row. Use this only as a comparison baseline
    against chunking.py's recursive splitter -- see
    illustrations/11_chunking_strategies.py."""

    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 0):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def split(self, text: str) -> List[str]:
        step = self.chunk_size - self.chunk_overlap
        if step <= 0:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        return [text[i:i + self.chunk_size] for i in range(0, len(text), step) if text[i:i + self.chunk_size].strip()]


# --------------------------------------------------------------------------
# Semantic chunking
# --------------------------------------------------------------------------

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def _split_sentences(text: str) -> List[str]:
    return [s.strip() for s in _SENTENCE_SPLIT_RE.split(text.replace("\n", " ")) if s.strip()]


class SemanticChunker:
    """
    Splits at points where consecutive-sentence embedding similarity drops
    below `threshold`, i.e. wherever the topic actually shifts, rather than
    at an arbitrary size. Requires a real embedder (BGEEmbedder.embed_passages)
    since the split decision depends on genuine sentence-pair similarity.

    threshold is corpus/document-type sensitive -- the same distance
    concentration described in Misconception 1 that makes a global relevance
    threshold unreliable also makes a single global coherence threshold
    unreliable here. Tune per document type; 0.55-0.7 is a reasonable
    starting range for BGE cosine similarity between adjacent sentences.
    """

    def __init__(self, embed_fn: Callable[[List[str]], np.ndarray], threshold: float = 0.6):
        self.embed_fn = embed_fn
        self.threshold = threshold

    def split(self, text: str) -> List[str]:
        sentences = _split_sentences(text)
        if len(sentences) <= 1:
            return sentences

        embeddings = self.embed_fn(sentences)
        # embeddings are pre-normalized (embed_passages normalizes), so dot product == cosine
        sims = [float(np.dot(embeddings[i], embeddings[i + 1])) for i in range(len(embeddings) - 1)]

        chunks, current = [], [sentences[0]]
        for sent, sim in zip(sentences[1:], sims):
            if sim < self.threshold:
                chunks.append(" ".join(current))
                current = []
            current.append(sent)
        chunks.append(" ".join(current))
        return chunks


# --------------------------------------------------------------------------
# Parent-child chunking
# --------------------------------------------------------------------------

@dataclass
class ParentChildResult:
    parents: dict          # parent_id -> parent text
    children: List[dict]   # [{child_id, parent_id, text}, ...]


class ParentChildChunker:
    """
    Splits a document into large "parent" sections first (paragraphs, by
    default), then splits each parent into small "child" chunks. Only the
    children are meant to be embedded/indexed for retrieval; the parent is
    stored in a plain lookup and substituted in at context-assembly time
    once its child scores well. This decouples retrieval precision (small
    chunks embed with less dilution -- Misconception 4) from generation
    context sufficiency (small chunks alone often lack context).
    """

    def __init__(self, parent_chunk_size: int = 800, child_chunk_size: int = 150, child_overlap: int = 20):
        self.parent_chunk_size = parent_chunk_size
        self.child_chunk_size = child_chunk_size
        self.child_overlap = child_overlap

    def split(self, document: Document) -> ParentChildResult:
        # Parents: paragraph-based groups up to parent_chunk_size.
        paragraphs = [p.strip() for p in document.text.split("\n\n") if p.strip()]
        parent_texts: List[str] = []
        buffer = ""
        for p in paragraphs:
            candidate = f"{buffer}\n\n{p}".strip() if buffer else p
            if len(candidate) <= self.parent_chunk_size:
                buffer = candidate
            else:
                if buffer:
                    parent_texts.append(buffer)
                buffer = p
        if buffer:
            parent_texts.append(buffer)

        parents = {f"{document.doc_id}_parent_{i}": text for i, text in enumerate(parent_texts)}

        children = []
        for parent_id, parent_text in parents.items():
            step = self.child_chunk_size - self.child_overlap
            for j, start in enumerate(range(0, len(parent_text), step)):
                child_text = parent_text[start:start + self.child_chunk_size].strip()
                if len(child_text) < 20:
                    continue
                children.append(
                    {
                        "child_id": f"{parent_id}_child_{j}",
                        "parent_id": parent_id,
                        "text": child_text,
                    }
                )

        return ParentChildResult(parents=parents, children=children)


# --------------------------------------------------------------------------
# Hierarchical chunking
# --------------------------------------------------------------------------

@dataclass
class HierarchicalIndex:
    doc_summaries: dict          # doc_id -> short summary text
    fine_chunks: dict            # doc_id -> list of fine-grained chunk texts


class HierarchicalChunker:
    """
    Builds a two-level index: a short summary per document (level 1) and
    fine-grained chunks per document (level 2, delegated to any chunker
    passed in via `fine_chunk_fn`). At query time, retrieval first matches
    against the small set of document summaries to narrow the corpus, then
    only runs fine-grained chunk retrieval within that narrowed subset --
    see illustrations/11_chunking_strategies.py for the two-stage query.

    summarize_fn defaults to a cheap extractive stand-in (first N chars);
    pass a real LLM-summarization function for production use.
    """

    def __init__(
        self,
        fine_chunk_fn: Callable[[str], List[str]],
        summarize_fn: Optional[Callable[[str], str]] = None,
        summary_chars: int = 300,
    ):
        self.fine_chunk_fn = fine_chunk_fn
        self.summarize_fn = summarize_fn or (lambda text: text[:summary_chars].rsplit(" ", 1)[0] + "...")

    def build(self, documents: List[Document]) -> HierarchicalIndex:
        doc_summaries = {doc.doc_id: self.summarize_fn(doc.text) for doc in documents}
        fine_chunks = {doc.doc_id: self.fine_chunk_fn(doc.text) for doc in documents}
        return HierarchicalIndex(doc_summaries=doc_summaries, fine_chunks=fine_chunks)
