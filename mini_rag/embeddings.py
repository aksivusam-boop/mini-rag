"""Embedding backends.

The ``Embedder`` protocol lets you drop in any model. ``HashingEmbedder`` is a
deterministic, offline bag-of-words feature hasher: good enough to demonstrate
semantic-ish retrieval and to test the pipeline without downloading a model or
calling an API. Swap in a real sentence-transformer or the Anthropic/Voyage
embeddings API for production quality.
"""
from __future__ import annotations

import re
from typing import Protocol

import numpy as np

_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


class Embedder(Protocol):
    dim: int

    def embed(self, text: str) -> np.ndarray: ...

    def embed_batch(self, texts: list[str]) -> np.ndarray: ...


class HashingEmbedder:
    """Hash tokens into a fixed-dimensional, L2-normalized vector.

    Uses the *hashing trick*: each token is mapped to a bucket via a stable hash
    and contributes a +/-1 weight, so vocabulary size is unbounded but the vector
    size is fixed. Cosine similarity over these vectors approximates term overlap.
    """

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim

    def _bucket(self, token: str) -> tuple[int, int]:
        h = _stable_hash(token)
        return h % self.dim, 1 if (h >> 31) & 1 == 0 else -1

    def embed(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        for tok in tokenize(text):
            idx, sign = self._bucket(tok)
            vec[idx] += sign
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec /= norm
        return vec

    def embed_batch(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.vstack([self.embed(t) for t in texts])


def _stable_hash(token: str) -> int:
    """FNV-1a — stable across processes, unlike Python's salted ``hash()``."""
    h = 0x811C9DC5
    for ch in token.encode("utf-8"):
        h ^= ch
        h = (h * 0x01000193) & 0xFFFFFFFF
    return h


def cosine_similarity(a: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Cosine similarity of vector ``a`` against each row of ``matrix``.

    Assumes rows may not be normalized; ``a`` is normalized here defensively.
    """
    if matrix.shape[0] == 0:
        return np.zeros(0, dtype=np.float32)
    a_norm = a / (np.linalg.norm(a) or 1.0)
    row_norms = np.linalg.norm(matrix, axis=1)
    row_norms[row_norms == 0] = 1.0
    return matrix @ a_norm / row_norms
