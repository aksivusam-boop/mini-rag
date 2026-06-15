"""Tie retrieval to generation.

The ``Generator`` protocol is the only LLM seam. ``ExtractiveGenerator`` needs no
model at all (it stitches together the retrieved context), so the whole RAG flow
is testable offline. ``build_prompt`` shows the grounded-prompt pattern you would
hand to Claude in production.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from .embeddings import Embedder
from .store import Retrieved, VectorStore


class Generator(Protocol):
    def generate(self, question: str, context: list[Retrieved]) -> str: ...


class ExtractiveGenerator:
    """A no-LLM baseline: return the highest-scoring retrieved snippet(s)."""

    def __init__(self, max_snippets: int = 1) -> None:
        self.max_snippets = max_snippets

    def generate(self, question: str, context: list[Retrieved]) -> str:
        if not context:
            return "I don't have any indexed information about that."
        return " […] ".join(r.chunk.text for r in context[: self.max_snippets])


def build_prompt(question: str, context: list[Retrieved]) -> str:
    """A grounded prompt: instruct the model to answer only from context."""
    blocks = "\n\n".join(
        f"[{i + 1}] (source={r.chunk.doc_id})\n{r.chunk.text}"
        for i, r in enumerate(context)
    )
    return (
        "Answer the question using only the context below. If the answer is not "
        "present, say you don't know.\n\n"
        f"Context:\n{blocks}\n\nQuestion: {question}\nAnswer:"
    )


@dataclass
class Answer:
    text: str
    sources: list[Retrieved]


class RAG:
    def __init__(
        self,
        generator: Generator | None = None,
        embedder: Embedder | None = None,
    ) -> None:
        self.store = VectorStore(embedder)
        self.generator: Generator = generator or ExtractiveGenerator()

    def add(self, text: str, doc_id: str) -> int:
        return self.store.add_document(text, doc_id)

    def ask(self, question: str, k: int = 3) -> Answer:
        retrieved = self.store.query(question, k=k)
        text = self.generator.generate(question, retrieved)
        return Answer(text=text, sources=retrieved)
