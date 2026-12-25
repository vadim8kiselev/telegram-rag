# Telegram RAG

An offline chat-history retrieval demo. The public fixture contains original,
fictional messages, including a release decision, a later correction, and a
distractor in another chat. No real Telegram account or messages are used.
This project is not affiliated with Telegram.

## Quickstart

Python 3.11+; no dependencies for the current import demo.

```sh
python -m telegram_rag --db demo.sqlite import fixtures/team.jsonl
python -m telegram_rag --db demo.sqlite import fixtures/team.jsonl
python -m telegram_rag --db demo.sqlite index -- -1001
python -m telegram_rag --db demo.sqlite embed -- -1001
python -m telegram_rag --db demo.sqlite search --user-id 101 --chat-id=-1001 "ORCHID-17 release Monday"
python -m unittest discover -s tests -v
```

The first command imports six messages; the second imports zero. The archive
uses SQLite and the compound key (chat ID, message ID). Per-chat cursors
record the highest imported ID. Out-of-order records are accepted; conflicting
re-imports fail atomically. Timestamps are normalized to UTC.

The index subdivides messages into bounded chunks with exact source offsets,
stable IDs, chat scope and reproducible rebuilding. The offline embedding
provider is a deterministic hashed lexical baseline with a small bilingual
glossary; it is not a learned or OpenAI model. Search uses cosine similarity
and returns source message IDs and offsets. A low-score query yields no hits.
Vector rebuilding is explicit; old vectors are deleted when chunks change.
The CLI has fictional user/chat grants and denies other combinations before
query embedding. Real bot authentication is not implemented.

## Ranking evaluation

```sh
python -m telegram_rag --db demo.sqlite index -- -1002
python -m telegram_rag --db demo.sqlite embed -- -1002
python -m telegram_rag --db demo.sqlite search --user-id 101 --chat-id=-1001 --rerank "When did we move the release, and why?"
python -m telegram_rag --db demo.sqlite evaluate fixtures/evaluation.json
```

Reranking combines cosine score, exact term coverage and a small recency boost
for time-sensitive queries. The fictional evaluation reports recall@3, MRR@3
and abstention on a labeled unknown query. On the five-question fixture both
baseline and reranked results scored 1.0 on all three metrics; the fixture is
too small to conclude that reranking improves real-world retrieval quality.
The reranker filters candidates lacking any exact normalized term overlap.

## Embedding adapter

`OpenAIEmbeddings` accepts a callable matching the OpenAI SDK's
`client.embeddings.create` method. Model and vector dimensions are included
in its index identity. It validates response shape/values and rejects text
transfer by default. The offline CLI still uses `HashEmbeddings`; it never
constructs an API client or reads an API key. Unit tests exercise the adapter
with simulated responses, errors, and chat-scoped retrieval.

An integration that supplies a real client must separately authorize the
data transfer and spending, manage the credentials securely, and establish
per-chat permission before rebuilding externally. The adapter's explicit
opt-in is not a substitute for those checks.

Next: an offline bot adapter with explicit user/chat authorization. A real Telegram adapter and
external model API are separate integration decisions requiring authorized
data, applicable terms, and secure credentials. No private chat exports,
session files, or API tokens should be committed.
