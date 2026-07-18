"""Streamlit UI: ask questions over G:\\My Drive (excluding 999_Private)."""
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent))

import streamlit as st  # noqa: E402

from generation.answer import answer_question  # noqa: E402
from ingest.pipeline import run_ingestion  # noqa: E402

st.set_page_config(page_title="Drive RAG", page_icon="📁")
st.title("📁 Ask your Drive")
st.caption("Indexes G:\\My Drive, excluding 999_Private.")

with st.sidebar:
    st.subheader("Index")
    if st.button("Refresh index"):
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
        with st.spinner("Ingesting new/changed files..."):
            run_ingestion()
        st.success("Index refreshed.")

if "history" not in st.session_state:
    st.session_state.history = []

for turn in st.session_state.history:
    with st.chat_message(turn["role"]):
        st.write(turn["content"])
        if turn.get("sources"):
            with st.expander("Sources"):
                for s in turn["sources"]:
                    if s["link"]:
                        st.markdown(f"- [{s['label']}]({s['link']})")
                    else:
                        st.markdown(f"- {s['label']}")

query = st.chat_input("Ask a question about your Drive files...")
if query:
    st.session_state.history.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.write(query)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            result = answer_question(query)
        st.write(result["answer"])
        if result["sources"]:
            with st.expander("Sources"):
                for s in result["sources"]:
                    if s["link"]:
                        st.markdown(f"- [{s['label']}]({s['link']})")
                    else:
                        st.markdown(f"- {s['label']}")

    st.session_state.history.append(
        {"role": "assistant", "content": result["answer"], "sources": result["sources"]}
    )
