"""mini-rag: a compact retrieval-augmented generation pipeline.

Chunk -> embed -> store -> retrieve -> (optionally) generate. Every stage is
swappable; the defaults run fully offline so you can study and test the flow
without a model or API key.
"""
from .chunking import Chunk, chunk_text
from .embeddings import Embedder, HashingEmbedder, cosine_similarity, tokenize
from .rag import RAG, Answer, ExtractiveGenerator, Generator, build_prompt
from .store import Retrieved, VectorStore

__all__ = [
    "Chunk",
    "chunk_text",
    "Embedder",
    "HashingEmbedder",
    "cosine_similarity",
    "tokenize",
    "RAG",
    "Answer",
    "ExtractiveGenerator",
    "Generator",
    "build_prompt",
    "Retrieved",
    "VectorStore",
]
__version__ = "0.1.0"
