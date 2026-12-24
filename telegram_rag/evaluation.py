from dataclasses import dataclass
from .ranking import ranked_search
from .retrieval import AccessPolicy, Retrieval


@dataclass(frozen=True)
class Metrics:
    recall_at_k: float
    mrr_at_k: float
    abstention_accuracy: float
    labeled_queries: int
    unknown_queries: int


def evaluate(retrieval: Retrieval, policy: AccessPolicy, cases: list[dict],
             k: int = 3, *, reranked: bool = False) -> Metrics:
    recalls = []
    reciprocal_ranks = []
    abstentions = []
    for case in cases:
        user, chat, query = case["user_id"], case["chat_id"], case["query"]
        relevant = set(case["relevant"])
        if reranked:
            hits = [result.hit for result in ranked_search(retrieval, policy, user, chat, query, k)]
        else:
            hits = retrieval.search(policy, user, chat, query, k)
        # Evaluate source messages rather than counting multiple chunks twice.
        ids = list(dict.fromkeys(hit.chunk.message_id for hit in hits))
        if not relevant:
            abstentions.append(float(not ids))
            continue
        recalls.append(len(relevant.intersection(ids)) / len(relevant))
        reciprocal_ranks.append(next((1 / (rank + 1) for rank, ident in enumerate(ids)
                                      if ident in relevant), 0.0))
    average = lambda values: round(sum(values) / len(values), 4) if values else 0.0
    return Metrics(average(recalls), average(reciprocal_ranks), average(abstentions),
                   len(recalls), len(abstentions))
