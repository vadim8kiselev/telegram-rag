from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
from typing import Iterable


@dataclass(frozen=True)
class Message:
    chat_id: int
    message_id: int
    sender_id: int
    sent_at: str
    text: str

    @classmethod
    def from_dict(cls, row: dict) -> "Message":
        for field in ("chat_id", "message_id", "sender_id"):
            if type(row.get(field)) is not int or row[field] == 0:
                raise ValueError(f"Invalid {field}")
        if row["message_id"] < 1 or row["sender_id"] < 1:
            raise ValueError("Message and sender IDs must be positive")
        text = row.get("text")
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Missing message text")
        stamp = datetime.fromisoformat(row["sent_at"])
        if stamp.tzinfo is None:
            raise ValueError("Timestamp must include timezone")
        return cls(row["chat_id"], row["message_id"], row["sender_id"],
                   stamp.astimezone(timezone.utc).isoformat(), text)

    def values(self):
        return self.chat_id, self.message_id, self.sender_id, self.sent_at, self.text


def read_jsonl(path: Path) -> Iterable[Message]:
    with path.open(encoding="utf-8") as file:
        for line_no, line in enumerate(file, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError("Expected an object")
                yield Message.from_dict(row)
            except (ValueError, KeyError, TypeError) as exc:
                raise ValueError(f"Invalid record at line {line_no}") from exc


class Archive:
    def __init__(self, connection: sqlite3.Connection):
        self.connection = connection
        connection.execute("PRAGMA foreign_keys = ON")
        connection.executescript("""
            create table if not exists message (
                chat_id integer not null, message_id integer not null,
                sender_id integer not null, sent_at text not null, text text not null,
                primary key(chat_id, message_id)
            );
            create table if not exists cursor (
                chat_id integer primary key, last_message_id integer not null
            );
        """)

    def import_messages(self, messages: Iterable[Message]) -> int:
        inserted = 0
        with self.connection:
            for msg in messages:
                result = self.connection.execute(
                    "insert into message values (?, ?, ?, ?, ?) on conflict do nothing",
                    msg.values())
                if result.rowcount:
                    inserted += 1
                else:
                    row = self.connection.execute(
                        "select sender_id, sent_at, text from message where chat_id=? and message_id=?",
                        (msg.chat_id, msg.message_id)).fetchone()
                    if tuple(row) != msg.values()[2:]:
                        raise ValueError("Conflicting message; fixture import is append-only")
                self.connection.execute("""
                    insert into cursor values (?, ?)
                    on conflict(chat_id) do update set last_message_id =
                    max(cursor.last_message_id, excluded.last_message_id)
                """, (msg.chat_id, msg.message_id))
        return inserted

    def cursor(self, chat_id: int) -> int:
        row = self.connection.execute(
            "select last_message_id from cursor where chat_id=?", (chat_id,)).fetchone()
        return row[0] if row else 0

    def messages(self, chat_id: int) -> list[Message]:
        rows = self.connection.execute(
            "select * from message where chat_id=? order by message_id", (chat_id,))
        return [Message(*row) for row in rows]
