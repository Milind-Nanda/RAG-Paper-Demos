"""
Loads raw documents from a folder into a normalized in-memory representation.

Supports .txt, .md natively. PDF support is included via pypdf if the
dependency is installed, but is optional so the core pipeline has no hard
dependency on a PDF library.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import List

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".txt", ".md", ".pdf"}


@dataclass
class Document:
    doc_id: str          # stable id derived from filename stem
    source: str           # original file path (string, for metadata/display)
    text: str


def _read_txt(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore")


def _read_pdf(path: Path) -> str:
    try:
        from pypdf import PdfReader
    except ImportError as e:
        raise ImportError(
            "pypdf is required to load PDF files. Install with `pip install pypdf`."
        ) from e
    reader = PdfReader(str(path))
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n".join(pages)


def load_documents(folder: Path) -> List[Document]:
    """
    Walk `folder` and load every supported file into a Document.

    doc_id is the filename stem, deduplicated with a numeric suffix if two
    files in different subfolders happen to share a stem. This id is what
    ground-truth files reference, so it must be deterministic across runs.
    """
    folder = Path(folder)
    if not folder.exists():
        raise FileNotFoundError(f"Documents folder not found: {folder}")

    documents: List[Document] = []
    seen_ids: dict[str, int] = {}

    for path in sorted(folder.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue

        try:
            if path.suffix.lower() == ".pdf":
                text = _read_pdf(path)
            else:
                text = _read_txt(path)
        except Exception as e:
            logger.warning("Skipping %s: failed to read (%s)", path, e)
            continue

        text = text.strip()
        if not text:
            logger.warning("Skipping %s: empty after extraction", path)
            continue

        base_id = path.stem
        count = seen_ids.get(base_id, 0)
        doc_id = base_id if count == 0 else f"{base_id}_{count}"
        seen_ids[base_id] = count + 1

        documents.append(Document(doc_id=doc_id, source=str(path), text=text))

    logger.info("Loaded %d documents from %s", len(documents), folder)
    return documents
