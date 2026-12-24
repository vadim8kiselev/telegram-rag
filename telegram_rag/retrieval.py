from dataclasses import dataclass
import json
import math
import sqlite3
from typing import Mapping, Sequence
from .chunks import Chunk, ChunkIndex
from .embeddings import EmbeddingProvider


@dataclass(frozen=True)
class AccessPolicy:
    grants: Mapping[int, frozenset[int]]

    def require(self, user_id: int, chat_id: int) -> None:
        if type(user_id) is not int or type(chat_id) is not int:
            raise PermissionError("Numeric user and chat IDs required")
        if chat_id not in self.grants.get(user_id, frozenset()):
            raise PermissionError("Chat is not authorized")


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float
    sent_at: str


def checked_vector(values: Sequence[float], dimensions: int) -> tuple[float, ...]:
    vector = tuple(float(value) for value in values)
    if len(vector) != dimensions or not all(math.isfinite(value) for value in vector):
        raise ValueError("Embedding dimensions or values are invalid")
    norm = math.sqrt(sum(value * value for value in vector))
    return tuple(value / norm for value in vector) if norm else vector


class Retrieval:
    def __init__(self, index: ChunkIndex, provider: EmbeddingProvider):
        self.index = index
        self.provider = provider
        self.db: sqlite3.Connection = index.connection
        self.db.execute("""
            create table if not exists embedding (
                chat_id integer not null, message_id integer not null,
                start integer not null, end integer not null, model_id text not null,
                vector text not null,
                primary key(chat_id, message_id, start, end, model_id),
                foreign key(chat_id, message_id, start, end)
                    references chunk(chat_id, message_id, start, end) on delete cascade
            )
        """)

    def rebuild(self, chat_id: int) -> int:
        # This small demo deliberately uses an offline provider. Remote ingestion
        # needs a separate consent gate before text can leave the process.
        with self.db:
            self.db.execute("delete from embedding where chat_id=? and model_id=?",
                            (chat_id, self.provider.model_id))
            chunks = self.index.chunks(chat_id)
            for part in chunks:
                vector = checked_vector(self.provider.embed(part.text), self.provider.dimensions)
                self.db.execute("insert into embedding values (?, ?, ?, ?, ?, ?)",
                    (part.chat_id, part.message_id, part.start, part.end,
                     self.provider.model_id, json.dumps(vector)))
        return len(chunks)

    def search(self, policy: AccessPolicy, user_id: int, chat_id: int, query: str,
               limit: int = 3, min_score: float = 0.12) -> list[Hit]:
        policy.require(user_id, chat_id)
        if not 1 <= limit <= 20 or not 0 < min_score <= 1:
            raise ValueError("Invalid retrieval limits")
        query_vector = checked_vector(self.provider.embed(query), self.provider.dimensions)
        rows = self.db.execute("""
            select c.chat_id, c.message_id, c.start, c.end, c.text, m.sent_at, e.vector
            from embedding e join chunk c using (chat_id, message_id, start, end)
            join message m using (chat_id, message_id)
            where e.chat_id=? and e.model_id=?
            """, (chat_id, self.provider.model_id))
        hits = []
        for row in rows:
            vector = checked_vector(json.loads(row[6]), self.provider.dimensions)
            score = sum(a * b for a, b in zip(query_vector, vector))
            if score >= min_score:
                hits.append(Hit(Chunk(*row[:5]), round(score, 8), row[5]))
        return sorted(hits, key=lambda hit: (-hit.score, hit.chunk.message_id, hit.chunk.start))[:limit]
