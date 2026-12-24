import argparse
from pathlib import Path
import sqlite3
import json
from dataclasses import asdict
from .archive import Archive, read_jsonl
from .chunks import ChunkIndex
from .embeddings import HashEmbeddings
from .retrieval import AccessPolicy, Retrieval


def main():
    parser = argparse.ArgumentParser(description="Offline synthetic chat archive")
    parser.add_argument("--db", type=Path, default=Path("demo.sqlite"))
    commands = parser.add_subparsers(dest="command", required=True)
    import_cmd = commands.add_parser("import", help="Import synthetic JSONL history")
    import_cmd.add_argument("file", type=Path)
    index_cmd = commands.add_parser("index", help="Build stable chunks for one synthetic chat")
    index_cmd.add_argument("chat_id", type=int)
    index_cmd.add_argument("--max-chars", type=int, default=600)
    embed_cmd = commands.add_parser("embed", help="Build offline fixture vectors")
    embed_cmd.add_argument("chat_id", type=int)
    search_cmd = commands.add_parser("search", help="Search an allowed fictional chat")
    search_cmd.add_argument("--user-id", type=int, required=True)
    search_cmd.add_argument("--chat-id", type=int, required=True)
    search_cmd.add_argument("query")
    args = parser.parse_args()
    with sqlite3.connect(args.db) as connection:
        archive = Archive(connection)
        if args.command == "import":
            print(f"Imported {archive.import_messages(read_jsonl(args.file))} messages")
        elif args.command == "index":
            print(f"Indexed {ChunkIndex(archive).rebuild(args.chat_id, args.max_chars)} chunks")
        elif args.command == "embed":
            retrieval = Retrieval(ChunkIndex(archive), HashEmbeddings())
            print(f"Embedded {retrieval.rebuild(args.chat_id)} chunks")
        elif args.command == "search":
            # CLI-only fixture grants. A real bot must bind a verified numeric
            # identity and must not trust a client-supplied user ID.
            policy = AccessPolicy({101: frozenset({-1001}), 201: frozenset({-1002})})
            retrieval = Retrieval(ChunkIndex(archive), HashEmbeddings())
            try:
                hits = retrieval.search(policy, args.user_id, args.chat_id, args.query)
            except PermissionError:
                parser.exit(2, "Chat is not authorized\n")
            print(json.dumps([asdict(hit) | {"chunk_id": hit.chunk.id} for hit in hits],
                             ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
