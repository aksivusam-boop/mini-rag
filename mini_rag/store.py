"""An in-memory vector store with top-k cosine retrieval."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .chunking import Chunk, chunk_text
from .embeddings import Embedder, HashingEmbedder, cosine_similarity


@dataclass(frozen=True)
class Retrieved:
    chunk: Chunk
    score: float


class VectorStore:
    def __init__(self, embedder: Embedder | None = None) -> None:
        self.embedder: Embedder = embedder or HashingEmbedder()
        self._chunks: list[Chunk] = []
        self._matrix: np.ndarray = np.zeros((0, self.embedder.dim), dtype=np.float32)

    def __len__(self) -> int:
        return len(self._chunks)

    def add_document(
        self, text: str, doc_id: str, *, size: int = 60, overlap: int = 15
    ) -> int:
        """Chunk, embed and index a document. Returns the number of chunks added."""
        chunks = chunk_text(text, doc_id, size=size, overlap=overlap)
        if not chunks:
            return 0
        vectors = self.embedder.embed_batch([c.text for c in chunks])
        self._chunks.extend(chunks)
        self._matrix = (
            vectors if self._matrix.shape[0] == 0 else np.vstack([self._matrix, vectors])
        )
        return len(chunks)

    def query(self, text: str, k: int = 3) -> list[Retrieved]:
        if not self._chunks:
            return []
        q = self.embedder.embed(text)
        scores = cosine_similarity(q, self._matrix)
        k = min(k, len(self._chunks))
        # argpartition for top-k, then sort just those k by score desc.
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top])]
        return [Retrieved(self._chunks[i], float(scores[i])) for i in top]
