from dataclasses import replace
from pathlib import Path
import sqlite3
import unittest
from telegram_rag.archive import Archive, Message, read_jsonl


FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "team.jsonl"


class ArchiveTest(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        self.archive = Archive(self.db)
        self.rows = list(read_jsonl(FIXTURE))

    def test_idempotent_and_chat_cursor(self):
        self.assertEqual(self.archive.import_messages(self.rows[:2]), 2)
        self.assertEqual(self.archive.cursor(-1001), 2)
        self.assertEqual(self.archive.import_messages(self.rows), 4)
        self.assertEqual(self.archive.import_messages(self.rows), 0)
        self.assertEqual(self.archive.cursor(-1001), 4)
        self.assertEqual(self.archive.cursor(-1002), 2)
        self.assertEqual(len(self.archive.messages(-1001)), 4)
        self.assertEqual(len(self.archive.messages(-1002)), 2)

    def test_out_of_order_records_are_not_lost(self):
        self.archive.import_messages([self.rows[3]])
        self.archive.import_messages([self.rows[0]])
        self.assertEqual(self.archive.cursor(-1001), 4)
        self.assertEqual([m.message_id for m in self.archive.messages(-1001)], [1, 4])

    def test_conflict_rolls_back_transaction(self):
        self.archive.import_messages(self.rows[:1])
        with self.assertRaises(ValueError):
            self.archive.import_messages([self.rows[1], replace(self.rows[0], text="changed")])
        self.assertEqual(self.archive.cursor(-1001), 1)
        self.assertEqual(len(self.archive.messages(-1001)), 1)

    def test_timestamp_and_type_validation(self):
        row = dict(chat_id=-1, message_id=1, sender_id=2, sent_at="2026-05-01T11:00:00+03:00", text="demo")
        self.assertEqual(Message.from_dict(row).sent_at, "2026-05-01T08:00:00+00:00")
        for changed in (dict(message_id=True), dict(text=" "), dict(sent_at="2026-05-01T11:00:00")):
            with self.assertRaises(ValueError):
                Message.from_dict(row | changed)


if __name__ == "__main__":
    unittest.main()
