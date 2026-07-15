"""
Chunking Strategies: fixed-size, recursive, semantic, parent-child,
hierarchical.

The semantic chunking step needs BAAI/bge-large-en-v1.5 downloaded (see
main README).

Run: python illustrations/11_chunking_strategies.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from chunking import chunk_document
from chunking_strategies import (
    FixedSizeChunker,
    HierarchicalChunker,
    ParentChildChunker,
    SemanticChunker,
)
from data_loader import load_documents


def run(run_semantic: bool = True):
    repo_root = Path(__file__).resolve().parent.parent
    docs = load_documents(repo_root / "sample_data")
    doc = next(d for d in docs if d.doc_id == "climate_change")

    print(f"Document: {doc.doc_id} ({len(doc.text)} chars)\n")

    # 1. Fixed-size (naive baseline)
    fixed = FixedSizeChunker(chunk_size=300, chunk_overlap=0).split(doc.text)
    print(f"1. FixedSizeChunker: {len(fixed)} chunks")
    boundary = fixed[0][-40:] + " | " + fixed[1][:40] if len(fixed) > 1 else ""
    print(f"   boundary example: ...{boundary}...\n")

    # 2. Recursive (this pipeline's production default, chunking.py)
    recursive = chunk_document(doc, chunk_size=300, chunk_overlap=0, min_chunk_size=50)
    print(f"2. Recursive chunker (production default): {len(recursive)} chunks")
    print(f"   first chunk ends: ...{recursive[0].text[-80:]!r}\n")

    # 3. Semantic (needs a real embedder)
    if run_semantic:
        from embeddings import BGEEmbedder
        embedder = BGEEmbedder()
        semantic_chunker = SemanticChunker(embed_fn=embedder.embed_passages, threshold=0.62)
        semantic = semantic_chunker.split(doc.text)
        print(f"3. SemanticChunker (threshold=0.62): {len(semantic)} chunks")
        for i, c in enumerate(semantic):
            print(f"   [{i}] ({len(c)} chars) {c[:70]!r}...")
        print()
    else:
        print("3. SemanticChunker: skipped (requires BGE model download)\n")

    # 4. Parent-child
    pc = ParentChildChunker(parent_chunk_size=600, child_chunk_size=120, child_overlap=15).split(doc)
    print(f"4. ParentChildChunker: {len(pc.parents)} parents, {len(pc.children)} children")
    sample_child = pc.children[2]
    print(f"   sample child ({len(sample_child['text'])} chars): {sample_child['text']!r}")
    print(f"   its parent ({len(pc.parents[sample_child['parent_id']])} chars): "
          f"{pc.parents[sample_child['parent_id']][:100]!r}...\n")

    # 5. Hierarchical (using the recursive chunker as the fine-grained layer)
    def fine_chunk_fn(text):
        from chunking import SEPARATORS, _recursive_split
        return _recursive_split(text, 300, SEPARATORS)

    hierarchical = HierarchicalChunker(fine_chunk_fn=fine_chunk_fn).build(docs)
    print(f"5. HierarchicalChunker: {len(hierarchical.doc_summaries)} document summaries")
    print(f"   summary for '{doc.doc_id}': {hierarchical.doc_summaries[doc.doc_id]!r}")
    print(f"   -> {len(hierarchical.fine_chunks[doc.doc_id])} fine-grained chunks beneath it")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-semantic", action="store_true", help="Skip the step requiring a BGE download")
    args = parser.parse_args()
    run(run_semantic=not args.skip_semantic)
