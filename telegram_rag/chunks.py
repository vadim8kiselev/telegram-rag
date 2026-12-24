from dataclasses import dataclass
import sqlite3
from .archive import Archive, Message


@dataclass(frozen=True)
class Chunk:
    chat_id: int
    message_id: int
    start: int
    end: int
    text: str

    @property
    def id(self) -> str:
        return f"{self.chat_id}:{self.message_id}:{self.start}-{self.end}"


def chunk_message(message: Message, max_chars: int = 600) -> list[Chunk]:
    """Split long messages at word boundaries when possible, preserving exact offsets."""
    if max_chars < 1:
        raise ValueError("max_chars must be positive")
    chunks = []
    start = 0
    while start < len(message.text):
        end = min(start + max_chars, len(message.text))
        if end < len(message.text):
            # Avoid tiny chunks on pathological input; split long words if needed.
            for index in range(end - 1, start + max_chars // 2 - 1, -1):
                if message.text[index].isspace():
                    end = index + 1
                    break
        chunks.append(Chunk(message.chat_id, message.message_id, start, end,
                            message.text[start:end]))
        start = end
    return chunks


class ChunkIndex:
    def __init__(self, archive: Archive):
        self.archive = archive
        self.connection: sqlite3.Connection = archive.connection
        self.connection.execute("""
            create table if not exists chunk (
                chat_id integer not null, message_id integer not null,
                start integer not null, end integer not null, text text not null,
                primary key (chat_id, message_id, start, end),
                foreign key (chat_id, message_id)
                    references message(chat_id, message_id) on delete cascade
            )
        """)

    def rebuild(self, chat_id: int, max_chars: int = 600) -> int:
        if max_chars < 1:
            raise ValueError("max_chars must be positive")
        with self.connection:
            # Obtain the write reservation before reading source messages.
            self.connection.execute("delete from chunk where chat_id=?", (chat_id,))
            chunks = [part for msg in self.archive.messages(chat_id)
                      for part in chunk_message(msg, max_chars)]
            self.connection.executemany("insert into chunk values (?, ?, ?, ?, ?)",
                ((part.chat_id, part.message_id, part.start, part.end, part.text)
                 for part in chunks))
        return len(chunks)

    def chunks(self, chat_id: int) -> list[Chunk]:
        rows = self.connection.execute("""
            select chat_id, message_id, start, end, text from chunk
            where chat_id=? order by message_id, start
            """, (chat_id,))
        return [Chunk(*row) for row in rows]
