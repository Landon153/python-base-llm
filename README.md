# Python Base LLM

Find the code behind an onboarding question, then ask a local model to explain it. Python Base LLM indexes Python and Markdown, shows source excerpts with line numbers, and can compare an Ollama answer grounded in those excerpts with the same model's answer without repository context.

```mermaid
flowchart LR
    A["Local Python & Markdown"] --> B["AST symbols & document sections"]
    B --> C[("SQLite FTS5")]
    Q["Onboarding question"] --> D["Rank source excerpts"]
    C --> D
    D --> E["Search results with line ranges"]
    D --> F["Ollama with evidence"]
    F --> G["Answer with cited excerpts"]
    Q -. "Optional comparison" .-> H["Same model without context"]
```

## Search the demo

Use Python 3.11 or newer with SQLite FTS5 enabled. Git is required to index a committed Git snapshot.

```bash
git clone https://github.com/Landon153/python-base-llm.git
cd python-base-llm
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .

python-base-llm index examples/dispatch
python-base-llm search "Where is exponential backoff capped?"
python-base-llm benchmark examples/questions.jsonl --top 3
```

The sample contains a job queue's lease management, retry policy, receipt generation and operations notes. The eight curated questions matched their expected file or line at rank 1 in the demo run. This benchmark measures retrieval on the bundled example. It does not score generated answers.

## Index a Python repository

```bash
python-base-llm --index project.sqlite3 index /path/to/project --github owner/repository
python-base-llm --index project.sqlite3 search "where do workers acquire a lease" --top 5
```

Pass a Git repository root to index its committed HEAD. If the commit is available on GitHub, `--github` adds links pinned to its SHA and exact line ranges. Point at a regular directory for an index of its current files. The indexer skips hidden directories, common build and vendor directories, symbolic links, and files larger than 384 KiB.

The Python parser groups definitions by symbol and splits long sections into bounded passages. Markdown passages follow headings outside code fences. SQLite ranks matches using symbol, path and body text. Re-run the index command after updating the source. Each successful build replaces its previous index atomically. The resulting database contains source text, so share it only with people who can access the indexed files.

## Ask Ollama

Install [Ollama](https://ollama.com/), start its local server if needed, and pull the example model.

```bash
ollama pull qwen2.5-coder:3b
python-base-llm ask "How does a worker extend its lease?" --compare
```

The assistant passes numbered excerpts to the model and checks that its citation IDs refer to supplied passages. A valid citation identifies a source for review. It does not independently validate the answer's claims. Use `--model` or `PBL_MODEL` to choose another Ollama model, and `PBL_OLLAMA_URL` to use a different loopback origin. Search and retrieval evaluation work with the Ollama server stopped.

### Browser interface

```bash
python -m pip install -e '.[ui]'
streamlit run app.py --server.address 127.0.0.1
```

Open the local URL printed by Streamlit. Choose source search, a cited answer, or the side-by-side comparison. Define `PBL_INDEX` before starting Streamlit to use a different index file.

## Evaluate another repository

Create a UTF-8 JSONL file with one question and a list of acceptable targets per line. A target can reference a relative path or a specific source line.

```json
{"question":"How are job retries delayed?","targets":["dispatch/retry.py#L9"]}
```

Run `python-base-llm benchmark questions.jsonl --top 5` against the matching index. The report contains hit rate, mean reciprocal rank and the first matching rank for each case.

## Development

```bash
python -m pip install -e '.[dev]'
ruff check .
ruff format --check .
pytest -q
```

The checks exercise committed snapshots, rank-based evaluation and Ollama's HTTP contract with a local fixture.

The onboarding and grounded-versus-baseline experiment was inspired by [Codebase Onboarding Assistant](https://github.com/hiendat04/codebase-onboarding-assistant).
