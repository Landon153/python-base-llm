"""A portable SQLite index with weighted lexical matching and stable source links."""

from __future__ import annotations

import re
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import quote

from python_base_llm.sources import Chunk, chunk_file, revision, source_files

APPLICATION_ID = 0x50424C4D
SCHEMA_VERSION = 1
GITHUB_REPO = re.compile(r"[A-Za-z0-9][A-Za-z0-9-]*/[A-Za-z0-9_.-]+")
WORDS = re.compile(r"[^\W_]+")
CAMEL_CASE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
STOP_WORDS = frozenset(
    "a an and are as at be by can code could did do does for from how i in is it "
    "me of on or should show that the this to was what when where which who will "
    "with would you".split()
)


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    url: str | None


def query_terms(text: str) -> list[str]:
    words = (piece.casefold() for word in WORDS.findall(text) for piece in CAMEL_CASE.split(word))
    return list(dict.fromkeys(word for word in words if len(word) > 1 and word not in STOP_WORDS))[
        :32
    ]


def open_index(path: Path) -> sqlite3.Connection:
    connection = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)
    try:
        app = connection.execute("PRAGMA application_id").fetchone()[0]
        version = connection.execute("PRAGMA user_version").fetchone()[0]
        if (app, version) != (APPLICATION_ID, SCHEMA_VERSION):
            raise ValueError("Expected a Python Base LLM index with the current schema version.")
    except (ValueError, sqlite3.Error):
        connection.close()
        raise
    return connection


def build(root: Path, destination: Path, github: str | None = None) -> dict:
    root = root.resolve()
    if not root.is_dir():
        raise ValueError("Choose a directory to index.")
    commit = revision(root)
    if github is not None and (not commit or not GITHUB_REPO.fullmatch(github)):
        raise ValueError("--github requires a Git repository and an owner/repository value.")
    if destination.is_symlink():
        raise ValueError("Use a real path for the index output.")
    if destination.exists():
        with closing(open_index(destination)):
            pass

    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as directory:
        temporary = Path(directory) / "index.sqlite3"
        with closing(sqlite3.connect(temporary)) as connection, connection:
            connection.execute(f"PRAGMA application_id = {APPLICATION_ID}")
            connection.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
            connection.execute("CREATE TABLE metadata (commit_sha TEXT, github TEXT)")
            connection.execute("INSERT INTO metadata VALUES (?, ?)", (commit, github))
            connection.execute(
                """CREATE VIRTUAL TABLE chunks USING fts5(
                    title, path, terms, body, start UNINDEXED, end UNINDEXED,
                    tokenize='porter unicode61'
                )"""
            )
            files = count = 0
            for path, data in source_files(root, commit):
                chunks = list(chunk_file(path, data))
                if not chunks:
                    continue
                files += 1
                count += len(chunks)
                connection.executemany(
                    "INSERT INTO chunks VALUES (?, ?, ?, ?, ?, ?)",
                    (
                        (
                            item.title,
                            item.path,
                            " ".join(query_terms(f"{item.title} {item.path} {item.text}")),
                            item.text,
                            item.start,
                            item.end,
                        )
                        for item in chunks
                    ),
                )
            if not count:
                raise ValueError("No readable Python or Markdown source was found.")
        temporary.replace(destination)
    return {"files": files, "chunks": count, "commit": commit, "github": github}


def search(index: Path, question: str, limit: int = 6) -> list[Hit]:
    if not 1 <= limit <= 30:
        raise ValueError("Choose a result limit between 1 and 30.")
    terms = query_terms(question)
    identifier = question.strip().strip("`")
    symbol = identifier if all(part.isidentifier() for part in identifier.split(".")) else ""
    if symbol and symbol not in terms:
        terms.insert(0, symbol)
    if not terms:
        return []
    match = " OR ".join(f'"{term}"' for term in terms)
    with closing(open_index(index)) as connection:
        commit, github = connection.execute("SELECT commit_sha, github FROM metadata").fetchone()
        rows = connection.execute(
            """SELECT path, start, end, title, body
               FROM chunks WHERE chunks MATCH :match
               ORDER BY CASE
                   WHEN title = :symbol THEN 0
                   WHEN substr(title, -length(:symbol) - 1) = '.' || :symbol THEN 1
                   ELSE 2
               END, bm25(chunks, 7.0, 3.0, 2.5, 1.0), path, start LIMIT :limit""",
            {"symbol": symbol, "match": match, "limit": limit},
        )
        return [
            Hit(Chunk(path, start, end, title, body), source_url(github, commit, path, start, end))
            for path, start, end, title, body in rows
        ]


def source_url(
    github: str | None,
    commit: str | None,
    path: str,
    start: int,
    end: int,
) -> str | None:
    if (
        github
        and commit
        and GITHUB_REPO.fullmatch(github)
        and re.fullmatch(r"[0-9a-f]{40}", commit)
    ):
        return f"https://github.com/{github}/blob/{commit}/{quote(path, safe='/')}#L{start}-L{end}"
    return None
