from pathlib import Path
import sqlite3
import unittest
from telegram_rag.archive import Archive, read_jsonl
from telegram_rag.chunks import ChunkIndex
from telegram_rag.embeddings import HashEmbeddings
from telegram_rag.retrieval import AccessPolicy, Retrieval


class RetrievalTest(unittest.TestCase):
    def setUp(self):
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        archive = Archive(db)
        archive.import_messages(read_jsonl(Path(__file__).resolve().parents[1] / "fixtures/team.jsonl"))
        index = ChunkIndex(archive)
        index.rebuild(-1001)
        index.rebuild(-1002)
        self.retrieval = Retrieval(index, HashEmbeddings())
        self.retrieval.rebuild(-1001)
        self.retrieval.rebuild(-1002)
        self.policy = AccessPolicy({101: frozenset({-1001}), 201: frozenset({-1002})})

    def test_score_and_citations(self):
        hits = self.retrieval.search(self.policy, 101, -1001, "ORCHID-17 release Monday")
        self.assertTrue(hits)
        self.assertIn(hits[0].chunk.message_id, (2, 3))
        self.assertTrue(all(hit.chunk.chat_id == -1001 for hit in hits))
        self.assertIn("ORCHID-17", hits[0].chunk.text)
        self.assertEqual(hits[0].chunk.start, 0)
        self.assertGreater(hits[0].score, 0)

    def test_unknown_and_empty_queries_abstain(self):
        self.assertEqual(self.retrieval.search(self.policy, 101, -1001, "aquarium penguin"), [])
        self.assertEqual(self.retrieval.search(self.policy, 101, -1001, "the and"), [])

    def test_access_checked_before_embedding(self):
        class NotCalled:
            model_id = "not-called"
            dimensions = 1
            def embed(self, text):
                raise AssertionError("Unauthorized query reached provider")
        retrieval = Retrieval(self.retrieval.index, NotCalled())
        for user, chat in ((101, -1002), (999, -1001)):
            with self.assertRaises(PermissionError):
                retrieval.search(self.policy, user, chat, "ORCHID-17")

    def test_reindex_invalidates_old_vectors(self):
        self.retrieval.index.rebuild(-1001, 14)
        self.assertEqual(self.retrieval.search(self.policy, 101, -1001, "ORCHID-17"), [])
        self.assertGreater(self.retrieval.rebuild(-1001), 4)
        self.assertTrue(self.retrieval.search(self.policy, 101, -1001, "ORCHID-17"))


if __name__ == "__main__":
    unittest.main()
