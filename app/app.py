"""
app.py
======
Streamlit front-end for the Document Q&A Chatbot.

Lets a user upload a PDF (tested up to ~500 pages), builds a FAISS
retrieval index over it using Hugging Face embeddings, and answers
natural-language questions about the document using a local,
open-source LLM — fully offline after the first model download,
no API key required.

Run with:
    streamlit run app/app.py
"""

import os
import sys
import time
import tempfile

import streamlit as st

# Allow running this file directly via `streamlit run app/app.py`
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.rag_pipeline import (
    load_and_split_pdf,
    get_embedding_model,
    build_faiss_index,
    generate_answer,
    DEFAULT_TOP_K,
)

st.set_page_config(
    page_title="Document Q&A Chatbot",
    page_icon="📄",
    layout="wide",
)

# --------------------------------------------------------------------------- #
# Session state
# --------------------------------------------------------------------------- #

if "index" not in st.session_state:
    st.session_state.index = None
if "doc_name" not in st.session_state:
    st.session_state.doc_name = None
if "chunk_count" not in st.session_state:
    st.session_state.chunk_count = 0
if "page_count" not in st.session_state:
    st.session_state.page_count = 0
if "messages" not in st.session_state:
    st.session_state.messages = []  # list of {"role": ..., "content": ..., "sources": [...]}


@st.cache_resource(show_spinner=False)
def cached_embedding_model():
    """Load the Hugging Face embedding model once per server process."""
    return get_embedding_model()


# --------------------------------------------------------------------------- #
# Sidebar — document upload & index building
# --------------------------------------------------------------------------- #

with st.sidebar:
    st.title("📄 Document Q&A")
    st.caption("RAG pipeline · LangChain + FAISS + Hugging Face")

    uploaded_file = st.file_uploader(
        "Upload a PDF (supports large, 500+ page documents)",
        type=["pdf"],
    )

    top_k = st.slider(
        "Chunks to retrieve per question",
        min_value=2, max_value=8, value=DEFAULT_TOP_K,
        help="More chunks = more context, but slower generation.",
    )

    build_clicked = st.button("Build / Rebuild Index", type="primary", use_container_width=True)

    if build_clicked:
        if uploaded_file is None:
            st.warning("Please upload a PDF first.")
        else:
            with st.spinner("Reading PDF and splitting into chunks..."):
                with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                    tmp.write(uploaded_file.getvalue())
                    tmp_path = tmp.name
                chunks = load_and_split_pdf(tmp_path)
                os.unlink(tmp_path)

            with st.spinner(
                f"Embedding {len(chunks)} chunks with Hugging Face "
                "sentence-transformers (first run downloads the model)..."
            ):
                embedder = cached_embedding_model()
                index = build_faiss_index(chunks, embedding_model=embedder)

            st.session_state.index = index
            st.session_state.doc_name = uploaded_file.name
            st.session_state.chunk_count = len(chunks)
            st.session_state.page_count = max(
                (c.metadata.get("page", 0) for c in chunks), default=0
            ) + 1
            st.session_state.messages = []
            st.success(f"Indexed '{uploaded_file.name}' successfully!")

    if st.session_state.index is not None:
        st.divider()
        st.markdown("**Current document**")
        st.write(f"📄 {st.session_state.doc_name}")
        st.write(f"📃 {st.session_state.page_count} pages")
        st.write(f"🧩 {st.session_state.chunk_count} chunks indexed")

        if st.button("Clear document", use_container_width=True):
            st.session_state.index = None
            st.session_state.doc_name = None
            st.session_state.messages = []
            st.rerun()

    st.divider()
    with st.expander("ℹ️ How this works"):
        st.markdown(
            "1. **Load** — the PDF is parsed page by page with `pypdf`.\n"
            "2. **Split** — text is chunked with LangChain's "
            "`RecursiveCharacterTextSplitter`.\n"
            "3. **Embed** — each chunk is embedded with the Hugging Face "
            "`all-MiniLM-L6-v2` sentence-transformer.\n"
            "4. **Index** — embeddings are stored in a FAISS vector index "
            "for fast similarity search.\n"
            "5. **Retrieve** — your question is embedded and matched "
            "against the index to find the most relevant chunks.\n"
            "6. **Generate** — the question + retrieved chunks are passed "
            "to a local `flan-t5-base` model to produce a grounded answer."
        )

# --------------------------------------------------------------------------- #
# Main chat area
# --------------------------------------------------------------------------- #

st.header("Ask questions about your document")

if st.session_state.index is None:
    st.info("👈 Upload a PDF and click **Build / Rebuild Index** to get started.")
else:
    # Render chat history
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("sources"):
                with st.expander("📚 Sources"):
                    for s in msg["sources"]:
                        page_label = f"Page {s.page + 1}" if s.page is not None else "Unknown page"
                        st.markdown(f"**{page_label}** (relevance score: {s.score:.3f})")
                        st.caption(s.content[:300] + ("..." if len(s.content) > 300 else ""))

    question = st.chat_input("Ask a question about the uploaded document...")

    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("Retrieving relevant passages and generating an answer..."):
                result = generate_answer(question, st.session_state.index, top_k=top_k)
            st.markdown(result.answer)
            st.caption(f"⏱️ {result.latency_seconds:.2f}s")
            if result.sources:
                with st.expander("📚 Sources"):
                    for s in result.sources:
                        page_label = f"Page {s.page + 1}" if s.page is not None else "Unknown page"
                        st.markdown(f"**{page_label}** (relevance score: {s.score:.3f})")
                        st.caption(s.content[:300] + ("..." if len(s.content) > 300 else ""))

        st.session_state.messages.append({
            "role": "assistant",
            "content": result.answer,
            "sources": result.sources,
        })
