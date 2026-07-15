"""
Recursive character-based chunker.

Implemented from scratch (no LangChain dependency) so the pipeline stays
light and the splitting logic is transparent. Strategy:

1. Try to split on the largest available separator (paragraph breaks).
2. If a resulting piece is still too big, recursively split it on the next
   separator down (single newline, then sentence-ending punctuation, then
   whitespace, then hard character cut as a last resort).
3. Reassemble pieces into chunks of ~chunk_size characters, carrying a
   character overlap between consecutive chunks to preserve context across
   chunk boundaries.

Chunk ids are deterministic (`{doc_id}_{index}`) so a ground-truth dataset
can reference them reproducibly across pipeline runs.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List

from data_loader import Document

SEPARATORS = ["\n\n", "\n", r"(?<=[.!?])\s+", " "]


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    text: str
    chunk_index: int
    source: str
    metadata: dict = field(default_factory=dict)


def _split_on_separator(text: str, sep: str) -> List[str]:
    if sep == " ":
        return text.split(" ")
    return re.split(sep, text)


def _recursive_split(text: str, chunk_size: int, separators: List[str]) -> List[str]:
    """Split `text` into pieces no longer than chunk_size where possible."""
    if len(text) <= chunk_size:
        return [text] if text.strip() else []

    if not separators:
        # Hard cut as a last resort.
        return [text[i:i + chunk_size] for i in range(0, len(text), chunk_size)]

    sep, rest_seps = separators[0], separators[1:]
    pieces = _split_on_separator(text, sep)

    results: List[str] = []
    buffer = ""
    join_char = "" if sep == r"(?<=[.!?])\s+" else (sep if sep != " " else " ")

    for piece in pieces:
        candidate = (buffer + join_char + piece) if buffer else piece
        if len(candidate) <= chunk_size:
            buffer = candidate
        else:
            if buffer:
                results.append(buffer)
            if len(piece) > chunk_size:
                # This single piece is still too big; recurse with finer separators.
                results.extend(_recursive_split(piece, chunk_size, rest_seps))
                buffer = ""
            else:
                buffer = piece
    if buffer:
        results.append(buffer)

    return results


def _fold_undersized_pieces(merged: List[str], min_chunk_size: int) -> List[str]:
    """
    A short leading fragment (e.g. a document title on its own paragraph)
    can end up as its own merged piece under min_chunk_size. If left alone,
    chunk_document's final filter drops it -- but by then _add_overlap has
    already used its tail as the *next* chunk's prefix, so that next chunk
    starts mid-word on a fragment whose other half was just discarded.
    Folding undersized pieces into a neighbor before overlap is computed
    keeps their content and prevents that mid-fragment starting point.
    """
    if min_chunk_size <= 0 or len(merged) <= 1:
        return merged

    folded = list(merged)
    i = 0
    while i < len(folded):
        if len(folded[i]) < min_chunk_size:
            if i + 1 < len(folded):
                folded[i + 1] = f"{folded[i]} {folded[i + 1]}".strip()
                folded.pop(i)
                continue  # re-check the newly merged piece at this index
            elif i > 0:
                folded[i - 1] = f"{folded[i - 1]} {folded[i]}".strip()
                folded.pop(i)
                i -= 1
        i += 1
    return folded


def _add_overlap(pieces: List[str], chunk_size: int, overlap: int, min_chunk_size: int = 0) -> List[str]:
    """Merge small adjacent pieces up to chunk_size, fold any piece still
    under min_chunk_size into a neighbor, then prepend a tail of the
    previous chunk to the next chunk's text to create overlap."""
    # First, greedily merge pieces into chunk_size-sized windows.
    merged: List[str] = []
    buffer = ""
    for piece in pieces:
        candidate = f"{buffer} {piece}".strip() if buffer else piece
        if len(candidate) <= chunk_size:
            buffer = candidate
        else:
            if buffer:
                merged.append(buffer)
            buffer = piece
    if buffer:
        merged.append(buffer)

    merged = _fold_undersized_pieces(merged, min_chunk_size)

    if overlap <= 0 or len(merged) <= 1:
        return merged

    overlapped: List[str] = [merged[0]]
    for i in range(1, len(merged)):
        prev_tail = merged[i - 1][-overlap:]
        overlapped.append((prev_tail + " " + merged[i]).strip())
    return overlapped


def chunk_document(
    document: Document,
    chunk_size: int = 500,
    chunk_overlap: int = 75,
    min_chunk_size: int = 50,
) -> List[Chunk]:
    raw_pieces = _recursive_split(document.text, chunk_size, SEPARATORS)
    overlapped_pieces = _add_overlap(raw_pieces, chunk_size, chunk_overlap, min_chunk_size)

    chunks: List[Chunk] = []
    for i, text in enumerate(overlapped_pieces):
        text = text.strip()
        if len(text) < min_chunk_size:
            continue
        chunks.append(
            Chunk(
                chunk_id=f"{document.doc_id}_{i}",
                doc_id=document.doc_id,
                text=text,
                chunk_index=i,
                source=document.source,
                metadata={"source": document.source, "doc_id": document.doc_id},
            )
        )
    return chunks


def chunk_documents(
    documents: List[Document],
    chunk_size: int = 500,
    chunk_overlap: int = 75,
    min_chunk_size: int = 50,
) -> List[Chunk]:
    all_chunks: List[Chunk] = []
    for doc in documents:
        all_chunks.extend(
            chunk_document(doc, chunk_size, chunk_overlap, min_chunk_size)
        )
    return all_chunks
