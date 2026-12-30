"""Collect bounded source snapshots and partition them by Python symbols or Markdown sections."""

from __future__ import annotations

import ast
import io
import os
import re
import subprocess
import tarfile
import tokenize
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

MAX_FILE_BYTES = 384 * 1024
MAX_CHUNK_LINES = 60
EXCLUDED = {"build", "dist", "node_modules", "site-packages", "vendor", "venv", "__pycache__"}
DEFINITION = (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
HEADING = re.compile(r"^\s{0,3}#{1,6}\s+(.+?)\s*#*\s*$")
FENCE = re.compile(r"^\s{0,3}(" + chr(96) + r"{3,}|~{3,})(.*)$")


@dataclass(frozen=True)
class Chunk:
    path: str
    start: int
    end: int
    title: str
    text: str


def git(root: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-C", str(root), *args],
        capture_output=True,
        text=True,
        check=False,
    )


def revision(root: Path) -> str | None:
    if not (root / ".git").exists():
        return None
    result = git(root, "rev-parse", "--verify", "HEAD")
    if result.returncode:
        raise ValueError("The Git repository has no readable HEAD commit.")
    return result.stdout.strip()


def eligible(path: Path) -> bool:
    return path.suffix.lower() in {".py", ".md"} and all(
        not part.startswith(".") and part not in EXCLUDED for part in path.parts
    )


def source_files(root: Path, commit: str | None) -> Iterator[tuple[str, bytes]]:
    if commit:
        with subprocess.Popen(
            ["git", "-C", str(root), "archive", "--format=tar", commit], stdout=subprocess.PIPE
        ) as process:
            try:
                with tarfile.open(fileobj=process.stdout, mode="r|") as archive:
                    for member in archive:
                        if (
                            member.isfile()
                            and member.size <= MAX_FILE_BYTES
                            and eligible(Path(member.name))
                        ):
                            item = archive.extractfile(member)
                            if item is not None:
                                with item:
                                    yield member.name, item.read()
                # Drain end padding before waiting for git.
                if process.stdout is not None:
                    while process.stdout.read(65536):
                        pass
                if process.wait():
                    raise ValueError("Git could not archive the selected commit.")
            finally:
                if process.poll() is None:
                    process.terminate()
        return

    for directory, folders, files in os.walk(root):
        parent = Path(directory)
        folders[:] = sorted(
            name
            for name in folders
            if not name.startswith(".")
            and name not in EXCLUDED
            and not (parent / name).is_symlink()
        )
        for name in sorted(files):
            path = parent / name
            relative = path.relative_to(root)
            if eligible(relative) and not path.is_symlink() and path.is_file():
                with path.open("rb") as stream:
                    data = stream.read(MAX_FILE_BYTES + 1)
                if len(data) <= MAX_FILE_BYTES:
                    yield relative.as_posix(), data


def python_sections(text: str, module: str) -> dict[int, str]:
    starts = {1: module}
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return starts

    def add(node: ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef, prefix: str) -> None:
        name = f"{prefix}.{node.name}" if prefix else node.name
        first = min((item.lineno for item in node.decorator_list), default=node.lineno)
        starts[first] = name
        if isinstance(node, ast.ClassDef):
            for child in node.body:
                if isinstance(child, DEFINITION):
                    add(child, name)
        # Start a new section after a symbol if ordinary statements follow it.
        end = node.end_lineno or node.lineno
        starts.setdefault(end + 1, prefix or module)

    for node in tree.body:
        if isinstance(node, DEFINITION):
            add(node, "")
    return starts


def markdown_sections(lines: list[str], title: str) -> dict[int, str]:
    starts = {1: title}
    fence = ""
    for number, line in enumerate(lines, 1):
        marker = FENCE.match(line)
        if marker:
            token, tail = marker.groups()
            if not fence:
                fence = token
            elif token[0] == fence[0] and len(token) >= len(fence) and not tail.strip():
                fence = ""
            continue
        heading = HEADING.match(line)
        if heading and not fence:
            starts[number] = heading[1]
    return starts


def chunk_file(path: str, data: bytes) -> Iterator[Chunk]:
    python = Path(path).suffix.lower() == ".py"
    try:
        encoding = tokenize.detect_encoding(io.BytesIO(data).readline)[0] if python else "utf-8-sig"
        body = data.decode(encoding)
    except (SyntaxError, UnicodeError, LookupError):
        return
    if "\0" in body:
        return
    lines = body.splitlines()
    title = Path(path).stem
    starts = python_sections(body, title) if python else markdown_sections(lines, title)
    boundaries = sorted(line for line in starts if line <= len(lines))
    for first, limit in zip(boundaries, [*boundaries[1:], len(lines) + 1], strict=False):
        for start in range(first, limit, MAX_CHUNK_LINES):
            end = min(start + MAX_CHUNK_LINES, limit) - 1
            text = "\n".join(lines[start - 1 : end])
            if text.strip():
                yield Chunk(path, start, end, starts[first], text)
