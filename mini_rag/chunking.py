"""Split documents into overlapping word-windows for retrieval.

Overlap keeps facts that straddle a chunk boundary retrievable from at least one
chunk. Word-based windows are simple and deterministic, which is plenty for a
reference implementation.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Chunk:
    text: str
    doc_id: str
    index: int  # position of this chunk within its document


def chunk_text(
    text: str, doc_id: str, *, size: int = 60, overlap: int = 15
) -> list[Chunk]:
    """Window ``text`` into chunks of ~``size`` words with ``overlap`` words shared.

    Raises ``ValueError`` if ``overlap >= size`` (which would never advance).
    """
    if size <= 0:
        raise ValueError("size must be positive")
    if overlap < 0 or overlap >= size:
        raise ValueError("overlap must satisfy 0 <= overlap < size")

    words = text.split()
    if not words:
        return []

    step = size - overlap
    chunks: list[Chunk] = []
    for i, start in enumerate(range(0, len(words), step)):
        window = words[start : start + size]
        if not window:
            break
        chunks.append(Chunk(text=" ".join(window), doc_id=doc_id, index=i))
        if start + size >= len(words):
            break
    return chunks
