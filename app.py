"""Run with streamlit run app.py. PBL_INDEX selects the SQLite index."""

import os
import sqlite3
from pathlib import Path

import streamlit as st

from python_base_llm.answer import ask
from python_base_llm.cli import DEFAULT_INDEX
from python_base_llm.index import Hit, search

st.set_page_config(page_title="Python Base LLM", layout="wide")
st.title("Ask the codebase")
index = Path(os.getenv("PBL_INDEX", str(DEFAULT_INDEX)))
if not index.is_file():
    st.error("Build an index with the CLI before opening this page.")
    st.stop()


def display_source(hit: Hit) -> None:
    source = hit.chunk
    with st.expander(f"{source.title} · {source.path}:{source.start}–{source.end}"):
        if hit.url:
            st.link_button("Open source on GitHub", hit.url)
        st.code(source.text, language="python" if source.path.endswith(".py") else "markdown")


with st.form("query"):
    question = st.text_input("Question", placeholder="Where is the queue lease renewed?")
    mode = st.radio(
        "Mode", ["Search sources", "Ask Ollama", "Compare with no context"], horizontal=True
    )
    submitted = st.form_submit_button("Run", type="primary")

if submitted and question.strip():
    try:
        with st.spinner("Working on your question…"):
            if mode == "Search sources":
                hits = search(index, question)
                if not hits:
                    st.info("No matching excerpts were found.")
                for hit in hits:
                    display_source(hit)
            else:
                result = ask(index, question, compare=mode == "Compare with no context")
                grounded, baseline = (
                    st.columns(2) if result.baseline is not None else (st.container(), None)
                )
                with grounded:
                    st.subheader("With repository context")
                    st.text(result.text)
                    for hit in result.sources:
                        display_source(hit)
                if baseline is not None:
                    baseline.subheader("Without repository context")
                    baseline.text(result.baseline)
    except (OSError, sqlite3.Error, ValueError) as exc:
        st.error(str(exc))
