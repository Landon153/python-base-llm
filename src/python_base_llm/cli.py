"""Build an index, retrieve passages, answer questions, and benchmark search."""

from __future__ import annotations

import argparse
import json
import sqlite3
from dataclasses import asdict
from pathlib import Path

from python_base_llm.answer import ask
from python_base_llm.evaluate import evaluate
from python_base_llm.index import Hit, build, search

DEFAULT_INDEX = Path(".python-base-llm.sqlite3")


def parser() -> argparse.ArgumentParser:
    cli = argparse.ArgumentParser(prog="python-base-llm", description=__doc__)
    cli.add_argument("--index", type=Path, default=DEFAULT_INDEX)
    commands = cli.add_subparsers(dest="command", required=True)

    create = commands.add_parser("index", help="Build or replace the index from local source.")
    create.add_argument("root", type=Path)
    create.add_argument(
        "--github", metavar="OWNER/REPO", help="Link to lines at the indexed commit."
    )

    lookup = commands.add_parser("search", help="Retrieve source excerpts without a model.")
    lookup.add_argument("question")
    lookup.add_argument("--top", type=int, default=5)
    lookup.add_argument("--json", action="store_true")

    assistant = commands.add_parser("ask", help="Generate a grounded answer with Ollama.")
    assistant.add_argument("question")
    assistant.add_argument("--model")
    assistant.add_argument("--top", type=int, default=6)
    assistant.add_argument(
        "--compare", action="store_true", help="Also ask the same model without context."
    )
    assistant.add_argument("--json", action="store_true")

    bench = commands.add_parser(
        "benchmark", help="Measure retrieval against questions with gold targets."
    )
    bench.add_argument("questions", type=Path)
    bench.add_argument("--top", type=int, default=3)
    return cli


def print_hit(hit: Hit, *, excerpt: bool) -> None:
    item = hit.chunk
    print(f"\n{item.path}:{item.start}-{item.end}  {item.title}")
    if hit.url:
        print(hit.url)
    if excerpt:
        print(item.text)


def main(argv: list[str] | None = None) -> int:
    cli = parser()
    args = cli.parse_args(argv)
    try:
        if args.command == "index":
            print(json.dumps(build(args.root, args.index, args.github), indent=2))
        elif args.command == "search":
            hits = search(args.index, args.question, args.top)
            if args.json:
                print(json.dumps([asdict(hit) for hit in hits], indent=2))
            elif hits:
                for hit in hits:
                    print_hit(hit, excerpt=True)
            else:
                print("No matching source excerpts were found.")
        elif args.command == "ask":
            answer = ask(args.index, args.question, args.model, args.top, args.compare)
            if args.json:
                print(json.dumps(asdict(answer), indent=2, ensure_ascii=False))
            else:
                print(answer.text)
                for source in answer.sources:
                    print_hit(source, excerpt=False)
                if answer.baseline is not None:
                    print("\nWithout repository context\n" + answer.baseline)
        else:
            print(json.dumps(evaluate(args.index, args.questions, args.top), indent=2))
    except (OSError, sqlite3.Error, ValueError) as exc:
        cli.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
