"""Simple, inspectable reranking over already-authorized candidates."""

from dataclasses import dataclass
from datetime import datetime
import re
from .embeddings import terms
from .retrieval import AccessPolicy, Hit, Retrieval


@dataclass(frozen=True)
class RankedHit:
    hit: Hit
    rank_score: float


def rerank(query: str, candidates: list[Hit], limit: int = 3) -> list[RankedHit]:
    if not 1 <= limit <= 20:
        raise ValueError("Invalid rank limit")
    if not candidates:
        return []
    query_terms = set(terms(query))
    if not query_terms:
        return []
    temporal = bool(re.search(r"\b(when|latest|current|moved?|changed?|когда|перенос\w*)\b", query.casefold()))
    times = [datetime.fromisoformat(hit.sent_at).timestamp() for hit in candidates]
    low, high = min(times), max(times)
    ranked = []
    for hit, timestamp in zip(candidates, times):
        source_terms = set(terms(hit.chunk.text))
        coverage = len(query_terms & source_terms) / len(query_terms)
        # Do not let hash collisions alone become citations in the demo.
        if not coverage:
            continue
        recency = (timestamp - low) / (high - low) if temporal and high > low else 0
        score = 0.65 * hit.score + 0.25 * coverage + 0.10 * recency
        ranked.append(RankedHit(hit, round(score, 8)))
    return sorted(ranked, key=lambda row: (-row.rank_score, row.hit.chunk.message_id,
                                           row.hit.chunk.start))[:limit]


def ranked_search(retrieval: Retrieval, policy: AccessPolicy, user_id: int,
                  chat_id: int, query: str, limit: int = 3) -> list[RankedHit]:
    if not 1 <= limit <= 20:
        raise ValueError("Invalid rank limit")
    candidates = retrieval.search(policy, user_id, chat_id, query,
                                  limit=max(limit, 10))
    return rerank(query, candidates, limit)
