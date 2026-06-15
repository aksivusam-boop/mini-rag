import unittest

import numpy as np

from mini_rag import RAG, HashingEmbedder, build_prompt, chunk_text, cosine_similarity


class TestChunking(unittest.TestCase):
    def test_overlap_and_coverage(self):
        text = " ".join(str(i) for i in range(100))
        chunks = chunk_text(text, "d", size=30, overlap=10)
        # every word index 0..99 appears in at least one chunk
        seen = set()
        for c in chunks:
            seen.update(int(w) for w in c.text.split())
        self.assertEqual(seen, set(range(100)))

    def test_invalid_overlap(self):
        with self.assertRaises(ValueError):
            chunk_text("a b c", "d", size=5, overlap=5)

    def test_empty(self):
        self.assertEqual(chunk_text("   ", "d"), [])


class TestEmbeddings(unittest.TestCase):
    def test_deterministic_and_normalized(self):
        emb = HashingEmbedder(dim=64)
        v1 = emb.embed("the quick brown fox")
        v2 = emb.embed("the quick brown fox")
        np.testing.assert_allclose(v1, v2)
        self.assertAlmostEqual(float(np.linalg.norm(v1)), 1.0, places=5)

    def test_similar_text_scores_higher(self):
        emb = HashingEmbedder(dim=512)
        related = emb.embed("cats and dogs are common pets")
        same = emb.embed("dogs and cats are popular pets")
        unrelated = emb.embed("quantum chromodynamics lattice gauge theory")
        m = np.vstack([same, unrelated])
        scores = cosine_similarity(related, m)
        self.assertGreater(scores[0], scores[1])


class TestRAG(unittest.TestCase):
    def setUp(self):
        self.rag = RAG(embedder=HashingEmbedder(dim=512))
        self.rag.add(
            "The Eiffel Tower is located in Paris and was completed in 1889.",
            "paris",
        )
        self.rag.add(
            "Mount Everest is the highest mountain on Earth at 8849 metres.",
            "everest",
        )

    def test_retrieves_relevant_document(self):
        ans = self.rag.ask("How tall is Mount Everest?", k=1)
        self.assertEqual(ans.sources[0].chunk.doc_id, "everest")
        self.assertIn("8849", ans.text)

    def test_build_prompt_grounds_on_sources(self):
        ans = self.rag.ask("Where is the Eiffel Tower?", k=2)
        prompt = build_prompt("Where is the Eiffel Tower?", ans.sources)
        self.assertIn("only the context", prompt)
        self.assertIn("source=", prompt)

    def test_empty_store_returns_graceful_message(self):
        empty = RAG()
        ans = empty.ask("anything?")
        self.assertEqual(ans.sources, [])
        self.assertIn("don't have", ans.text)


if __name__ == "__main__":
    unittest.main()
