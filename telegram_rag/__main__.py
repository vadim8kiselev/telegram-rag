import argparse
from pathlib import Path
import sqlite3
from .archive import Archive, read_jsonl


def main():
    parser = argparse.ArgumentParser(description="Offline synthetic chat archive")
    parser.add_argument("--db", type=Path, default=Path("demo.sqlite"))
    commands = parser.add_subparsers(dest="command", required=True)
    import_cmd = commands.add_parser("import", help="Import synthetic JSONL history")
    import_cmd.add_argument("file", type=Path)
    args = parser.parse_args()
    with sqlite3.connect(args.db) as connection:
        archive = Archive(connection)
        if args.command == "import":
            print(f"Imported {archive.import_messages(read_jsonl(args.file))} messages")


if __name__ == "__main__":
    main()
