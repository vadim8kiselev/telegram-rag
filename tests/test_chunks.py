import sqlite3
import unittest
from telegram_rag.archive import Archive, Message
from telegram_rag.chunks import ChunkIndex, chunk_message


class ChunkTest(unittest.TestCase):
    def setUp(self):
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        self.archive = Archive(db)
        self.first = Message(-1001, 1, 1, "2026-05-01T00:00:00+00:00",
                             "First message with long words и кириллицей")
        self.second = Message(-1002, 1, 2, "2026-05-01T01:00:00+00:00", "Different chat")
        self.archive.import_messages([self.first, self.second])
        self.index = ChunkIndex(self.archive)

    def test_chunk_bounds_and_exact_reconstruction(self):
        for size in (1, 7, 16, 600):
            chunks = chunk_message(self.first, size)
            self.assertEqual("".join(part.text for part in chunks), self.first.text)
            for part in chunks:
                self.assertLessEqual(len(part.text), size)
                self.assertEqual(part.text, self.first.text[part.start:part.end])
            self.assertEqual(len({part.id for part in chunks}), len(chunks))
        with self.assertRaises(ValueError):
            chunk_message(self.first, 0)

    def test_rebuild_is_stable_and_scoped(self):
        self.index.rebuild(-1001, 12)
        self.index.rebuild(-1002)
        previous = self.index.chunks(-1001)
        self.assertEqual(self.index.rebuild(-1001, 12), len(previous))
        self.assertEqual(self.index.chunks(-1001), previous)
        self.assertEqual(len(self.index.chunks(-1002)), 1)
        self.assertEqual(self.index.rebuild(-9999), 0)

    def test_chunk_cleanup_on_message_delete(self):
        self.index.rebuild(-1001, 12)
        with self.archive.connection:
            self.archive.connection.execute("delete from message where chat_id=?", (-1001,))
        self.assertEqual(self.index.chunks(-1001), [])


if __name__ == "__main__":
    unittest.main()
