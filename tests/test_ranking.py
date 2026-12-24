from pathlib import Path
import json
import sqlite3
import unittest
from telegram_rag.archive import Archive, read_jsonl
from telegram_rag.chunks import ChunkIndex
from telegram_rag.embeddings import HashEmbeddings
from telegram_rag.evaluation import evaluate
from telegram_rag.ranking import ranked_search
from telegram_rag.retrieval import AccessPolicy, Retrieval


class RankingTest(unittest.TestCase):
    def setUp(self):
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        archive = Archive(db)
        fixtures = Path(__file__).resolve().parents[1] / "fixtures"
        archive.import_messages(read_jsonl(fixtures / "team.jsonl"))
        index = ChunkIndex(archive)
        self.retrieval = Retrieval(index, HashEmbeddings())
        for chat in (-1001, -1002):
            index.rebuild(chat)
            self.retrieval.rebuild(chat)
        self.policy = AccessPolicy({101: frozenset({-1001}), 201: frozenset({-1002})})
        self.cases = json.loads((fixtures / "evaluation.json").read_text())

    def test_correction_precedes_outdated_decision(self):
        results = ranked_search(self.retrieval, self.policy, 101, -1001,
                                "When did we move the release, and why?")
        self.assertTrue(results)
        self.assertIn(results[0].hit.chunk.message_id, (2, 3))
        self.assertTrue(all(row.hit.chunk.chat_id == -1001 for row in results))
        self.assertEqual(ranked_search(self.retrieval, self.policy, 101, -1001, "aquarium penguin"), [])

    def test_fixture_metrics_and_isolation(self):
        for reranked in (False, True):
            metrics = evaluate(self.retrieval, self.policy, self.cases, reranked=reranked)
            self.assertEqual(metrics.labeled_queries, 4)
            self.assertEqual(metrics.unknown_queries, 1)
            self.assertGreaterEqual(metrics.recall_at_k, 0.75)
            self.assertGreaterEqual(metrics.mrr_at_k, 0.75)
            self.assertEqual(metrics.abstention_accuracy, 1.0)
        with self.assertRaises(PermissionError):
            ranked_search(self.retrieval, self.policy, 101, -1002, "ORCHID-17")


if __name__ == "__main__":
    unittest.main()
