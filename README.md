# mini-rag

A compact, readable **retrieval-augmented generation (RAG)** pipeline:

```
document ──chunk──► chunks ──embed──► vectors ──store──► top-k retrieve ──► grounded answer
```

Every stage is a small, swappable component. The defaults (`HashingEmbedder` +
`ExtractiveGenerator`) run **fully offline**, so you can read, run and test the
whole flow without downloading a model or setting an API key — then swap in real
embeddings and Claude for production.

## Quickstart

```python
from mini_rag import RAG

rag = RAG()
rag.add("The Eiffel Tower is in Paris and was completed in 1889.", doc_id="paris")
rag.add("Mount Everest is 8849 metres tall.", doc_id="everest")

answer = rag.ask("How tall is Everest?", k=1)
print(answer.text)                      # -> the matching snippet
print(answer.sources[0].chunk.doc_id)   # -> "everest"
```

## Going to production

Two seams take you from toy to real:

```python
from mini_rag import RAG
# 1) better embeddings — plug in sentence-transformers or an embeddings API
# 2) a real generator — use the grounded prompt with Claude:
from mini_rag import build_prompt

prompt = build_prompt(question, answer.sources)   # instructs "answer only from context"
# send `prompt` to the Anthropic Messages API and return the completion
```

## How it works

- **Chunking** uses overlapping word windows so boundary-spanning facts stay
  retrievable (`chunk_text`).
- **Embeddings** use the hashing trick (FNV-1a → fixed-dim, L2-normalized
  vectors). Stable across processes, unlike Python's salted `hash()`.
- **Retrieval** is exact cosine similarity with `argpartition` top-k.
- **Generation** is pluggable behind a one-method `Generator` protocol.

## Tests

```bash
pip install -r requirements.txt
python -m unittest discover -s tests -v
```

## License

MIT — see [LICENSE](LICENSE).
