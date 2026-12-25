from pathlib import Path
import sqlite3
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from telegram_rag.archive import Archive, read_jsonl
from telegram_rag.chunks import ChunkIndex
from telegram_rag.embeddings import HashEmbeddings
from telegram_rag.openai_embeddings import OpenAIEmbeddings
from telegram_rag.retrieval import AccessPolicy, Retrieval


def response(vector, index=0):
    return SimpleNamespace(data=[SimpleNamespace(index=index, embedding=vector)])


class OpenAIEmbeddingsTest(unittest.TestCase):
    def test_opt_in_and_request_contract(self):
        create = Mock(return_value=response([0.5, -0.25]))
        with self.assertRaises(PermissionError):
            OpenAIEmbeddings(create, dimensions=2).embed("fictional sample")
        create.assert_not_called()

        adapter = OpenAIEmbeddings(create, dimensions=2, allow_text_transfer=True)
        self.assertEqual(adapter.embed("fictional sample"), (0.5, -0.25))
        create.assert_called_once_with(
            model="text-embedding-3-small", input="fictional sample",
            dimensions=2, encoding_format="float",
        )
        self.assertEqual(adapter.embed(" "), (0.0, 0.0))
        self.assertEqual(create.call_count, 1)
        self.assertNotEqual(adapter.model_id, HashEmbeddings.model_id)
        self.assertNotEqual(adapter.model_id, OpenAIEmbeddings(create, dimensions=3).model_id)

    def test_rejects_invalid_responses(self):
        for result in (response([1]), response([float("nan"), 0]),
                       response([True, 0]), response([1, 0], index=1),
                       SimpleNamespace(data=[]), response("12")):
            with self.subTest(result=result):
                adapter = OpenAIEmbeddings(Mock(return_value=result), dimensions=2,
                                           allow_text_transfer=True)
                with self.assertRaisesRegex(ValueError, "Invalid embedding"):
                    adapter.embed("fictional sample")

    def test_provider_error_is_sanitized(self):
        adapter = OpenAIEmbeddings(Mock(side_effect=OSError("fictional sensitive text")),
                                   dimensions=2, allow_text_transfer=True)
        with self.assertRaisesRegex(RuntimeError, "^Embedding provider request failed$"):
            adapter.embed("fictional sample")

    def test_model_and_dimension_validation(self):
        for options in ({"model": "unknown"}, {"dimensions": 0},
                        {"dimensions": 1537}, {"dimensions": True},
                        {"allow_text_transfer": "false"}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                OpenAIEmbeddings(Mock(), **options)

    def test_retrieval_uses_adapter_only_for_allowed_query(self):
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        archive = Archive(db)
        archive.import_messages(read_jsonl(Path(__file__).resolve().parents[1] / "fixtures/team.jsonl"))
        index = ChunkIndex(archive)
        index.rebuild(-1001)
        index.rebuild(-1002)
        create = Mock(side_effect=lambda **kw: response(
            [1.0, 0.0] if "ORCHID-17" in kw["input"] else [0.0, 1.0]))
        provider = OpenAIEmbeddings(create, dimensions=2, allow_text_transfer=True)
        retrieval = Retrieval(index, provider)
        self.assertEqual(retrieval.rebuild(-1001), len(index.chunks(-1001)))
        calls = create.call_count
        policy = AccessPolicy({101: frozenset({-1001})})
        with self.assertRaises(PermissionError):
            retrieval.search(policy, 101, -1002, "fictional sample")
        self.assertEqual(create.call_count, calls)
        hits = retrieval.search(policy, 101, -1001, "ORCHID-17")
        self.assertTrue(hits)
        self.assertTrue(all(hit.chunk.chat_id == -1001 for hit in hits))

    def test_failed_rebuild_preserves_previous_vectors(self):
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        archive = Archive(db)
        archive.import_messages(read_jsonl(Path(__file__).resolve().parents[1] / "fixtures/team.jsonl"))
        index = ChunkIndex(archive)
        index.rebuild(-1001)
        create = Mock(return_value=response([1.0, 0.0]))
        retrieval = Retrieval(index, OpenAIEmbeddings(create, dimensions=2,
                                                      allow_text_transfer=True))
        retrieval.rebuild(-1001)
        before = db.execute("select * from embedding order by message_id, start").fetchall()
        create.side_effect = [response([0.0, 1.0]), OSError("offline")]
        with self.assertRaises(RuntimeError):
            retrieval.rebuild(-1001)
        self.assertEqual(db.execute("select * from embedding order by message_id, start").fetchall(),
                         before)


if __name__ == "__main__":
    unittest.main()
