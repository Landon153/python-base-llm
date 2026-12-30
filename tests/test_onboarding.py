import json
import subprocess
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread

import pytest

from python_base_llm.answer import ask
from python_base_llm.cli import main
from python_base_llm.index import build, search
from python_base_llm.sources import chunk_file

DEMO = Path(__file__).resolve().parents[1] / "examples"


def test_split_python_classes_and_decorated_methods():
    code = b"class Ledger:\n    @property\n    def balance(self):\n        return 5\n"
    chunks = list(chunk_file("ledger.py", code))
    assert [(item.title, item.start, item.end) for item in chunks] == [
        ("Ledger", 1, 1),
        ("Ledger.balance", 2, 4),
    ]


def test_markdown_ignores_headings_inside_fences():
    body = "# Outside\n" + "\x60" * 3 + "\n## Inside\n" + "\x60" * 3 + "\n## After\n"
    chunks = list(chunk_file("guide.md", body.encode()))
    assert [(item.title, item.start, item.end) for item in chunks] == [
        ("Outside", 1, 4),
        ("After", 5, 5),
    ]


def test_snapshot_links_match_the_commit_bytes(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    target = repo / "worker job.py"
    target.write_text("def committed_worker():\n    return 'receipt'\n")
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    subprocess.run(["git", "-C", str(repo), "add", "."], check=True)
    subprocess.run(
        [
            "git",
            "-C",
            str(repo),
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.com",
            "-c",
            "commit.gpgsign=false",
            "commit",
            "-qm",
            "Snapshot",
        ],
        check=True,
    )
    target.write_text("def dirty_workspace():\n    return 'draft'\n")
    index = tmp_path / "repo.sqlite3"
    snapshot = build(repo, index, "owner/repo")
    hit, *_ = search(index, "committed_worker")
    assert hit.chunk.text.endswith("    return 'receipt'")
    assert hit.url == (
        f"https://github.com/owner/repo/blob/{snapshot['commit']}/worker%20job.py#L1-L2"
    )
    assert not search(index, "workspace draft")


def test_failed_rebuild_leaves_existing_index(tmp_path):
    index = tmp_path / "demo.sqlite3"
    build(DEMO / "dispatch", index)
    hits = search(index, "retry backoff")
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(ValueError, match="No readable"):
        build(empty, index)
    assert search(index, "retry backoff") == hits


def test_exact_python_identifier_ranks_first(tmp_path):
    tree = tmp_path / "tree"
    tree.mkdir()
    (tree / "source.py").write_text(
        "def python_sections():\n    return 1\n\n"
        "def markdown_sections():\n    return python_sections()\n"
    )
    index = tmp_path / "source.sqlite3"
    build(tree, index)
    assert search(index, "`python_sections`", 1)[0].chunk.title == "python_sections"


def test_plain_directory_ignores_hidden_files_and_symlinks(tmp_path):
    tree = tmp_path / "tree"
    tree.mkdir()
    (tree / ".private.py").write_text("secret_marker = 1\n")
    foreign = tmp_path / "foreign.py"
    foreign.write_text("foreign_marker = 1\n")
    (tree / "linked.py").symlink_to(foreign)
    (tree / "visible.py").write_text("normal_marker = 1\n")
    index = tmp_path / "source.sqlite3"
    assert build(tree, index)["files"] == 1
    assert not search(index, "foreign secret")


def test_search_and_benchmark_cli(tmp_path, capsys):
    args = ["--index", str(tmp_path / "demo.sqlite3")]
    assert main([*args, "index", str(DEMO / "dispatch")]) == 0
    capsys.readouterr()
    assert main([*args, "search", "exponential backoff", "--json"]) == 0
    chunks = json.loads(capsys.readouterr().out)
    assert chunks[0]["chunk"]["title"] == "retry_delay"
    assert main([*args, "benchmark", str(DEMO / "questions.jsonl")]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["questions"] == 8
    assert report["hit_rate"] >= 0.875


@pytest.mark.parametrize("invalid_citation", [False, True])
def test_ollama_chat_and_citations(tmp_path, monkeypatch, invalid_citation):
    index = tmp_path / "demo.sqlite3"
    build(DEMO / "dispatch", index)
    supplied = []

    class ChatHandler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            supplied.append((self.path, body))
            prompt = json.loads(body["messages"][-1]["content"])
            if "evidence" in prompt:
                result = {
                    "answer": "The delay doubles.",
                    "citations": [999 if invalid_citation else 1],
                }
            else:
                result = {"answer": "I cannot identify the policy.", "citations": []}
            data = json.dumps({"message": {"content": json.dumps(result)}}).encode()
            self.send_response(200)
            self.end_headers()
            self.wfile.write(data)

    with ThreadingHTTPServer(("127.0.0.1", 0), ChatHandler) as server:
        worker = Thread(target=server.serve_forever)
        worker.start()
        try:
            monkeypatch.setenv("PBL_OLLAMA_URL", f"http://127.0.0.1:{server.server_port}")
            if invalid_citation:
                with pytest.raises(ValueError, match="outside the supplied evidence"):
                    ask(index, "exponential backoff", model="test-model", compare=True)
            else:
                result = ask(index, "exponential backoff", model="test-model", compare=True)
                assert result.sources[0].chunk.title == "retry_delay"
                assert result.baseline == "I cannot identify the policy."
        finally:
            server.shutdown()
            worker.join()
    assert [path for path, _ in supplied] == ["/api/chat", "/api/chat"]
    assert all(body["model"] == "test-model" for _, body in supplied)
    assert "evidence" not in json.loads(supplied[0][1]["messages"][-1]["content"])
