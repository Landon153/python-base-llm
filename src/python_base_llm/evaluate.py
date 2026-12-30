"""Measure whether search finds gold files or line ranges without an LLM."""

from __future__ import annotations

import json
from pathlib import Path

from python_base_llm.index import Hit, search


def matches(hit: Hit, target: str) -> bool:
    path, _, line = target.partition("#L")
    return hit.chunk.path == path and (not line or hit.chunk.start <= int(line) <= hit.chunk.end)


def evaluate(index: Path, questions: Path, limit: int) -> dict:
    rows = []
    for number, line in enumerate(questions.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            case = json.loads(line)
            question, targets = case["question"], case["targets"]
            if (
                not isinstance(question, str)
                or not question.strip()
                or not isinstance(targets, list)
                or not targets
            ):
                raise ValueError
            for target in targets:
                path, _, line_ref = target.partition("#L")
                if not path or ("#L" in target and (not line_ref.isdecimal() or int(line_ref) < 1)):
                    raise ValueError
        except (ValueError, AttributeError, KeyError, TypeError) as exc:
            raise ValueError(f"Invalid benchmark case on line {number}.") from exc
        hits = search(index, question, limit)
        rank = next(
            (i for i, hit in enumerate(hits, 1) if any(matches(hit, target) for target in targets)),
            None,
        )
        rows.append({"question": question, "targets": targets, "rank": rank})
    if not rows:
        raise ValueError("Benchmark file contains no questions.")
    return {
        "questions": len(rows),
        "k": limit,
        "hit_rate": sum(row["rank"] is not None for row in rows) / len(rows),
        "mrr": sum(1 / row["rank"] for row in rows if row["rank"] is not None) / len(rows),
        "cases": rows,
    }
