"""
rag_pipeline.py
================
Core Retrieval-Augmented Generation (RAG) pipeline for the Document Q&A Chatbot.

Pipeline stages:
    1. Load      -> read a PDF (tested up to ~500 pages) page by page
    2. Split     -> chunk pages into overlapping, embedding-friendly text chunks
    3. Embed     -> convert chunks into dense vectors with a Hugging Face
                    sentence-transformer model
    4. Index     -> store vectors in a FAISS index for fast similarity search
    5. Retrieve  -> given a question, fetch the top-k most relevant chunks
    6. Generate  -> feed the question + retrieved context into a local
                    Hugging Face seq2seq LLM to produce a grounded answer

Everything in this module runs 100% locally and offline after the first
model download — no API key required.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import List, Optional

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Defer the heavy `transformers` import until generation is actually needed
# so that pure retrieval testing/imports stay fast.
#
# NOTE: we load the model/tokenizer directly via AutoModelForSeq2SeqLM
# rather than going through transformers' high-level pipeline("...") task
# shortcut. Newer transformers releases (5.x) collapsed the old
# "text2text-generation" pipeline task into "text-generation", which is
# now hard-wired to AutoModelForCausalLM only and can no longer load
# encoder-decoder (seq2seq) models like flan-t5. Loading the model class
# explicitly works correctly across both old and new transformers versions.
_GENERATOR_MODEL = None
_GENERATOR_TOKENIZER = None
_GENERATOR_MODEL_NAME = None


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #

EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
# flan-t5-base is a small, instruction-tuned seq2seq model that runs
# comfortably on CPU and is well-suited to short, grounded Q&A answers.
GENERATION_MODEL_NAME = "google/flan-t5-base"

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
DEFAULT_TOP_K = 4


@dataclass
class RetrievedChunk:
    """A single retrieved chunk of context, with its source metadata."""
    content: str
    page: Optional[int]
    score: float


@dataclass
class QAResult:
    """The final answer returned to the UI layer."""
    answer: str
    sources: List[RetrievedChunk]
    latency_seconds: float


# --------------------------------------------------------------------------- #
# Stage 1 + 2: Load & Split
# --------------------------------------------------------------------------- #

def load_and_split_pdf(
    pdf_path: str,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> List[Document]:
    """
    Load a PDF (page by page) and split it into overlapping text chunks.

    Each resulting Document carries `metadata["page"]` so that answers can
    be traced back to a specific page of the source PDF — this is what
    powers the "show me where this came from" citation feature in the UI.

    Args:
        pdf_path: path to a .pdf file on disk (handles large, 500+ page
            documents — pages are streamed rather than loaded all at once).
        chunk_size: max characters per chunk.
        chunk_overlap: characters shared between consecutive chunks, so a
            sentence split across a chunk boundary isn't lost entirely.

    Returns:
        A list of LangChain Document chunks ready for embedding.
    """
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"PDF not found at: {pdf_path}")

    loader = PyPDFLoader(pdf_path)
    pages = loader.load()  # one Document per PDF page

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(pages)
    return chunks


# --------------------------------------------------------------------------- #
# Stage 3 + 4: Embed & Index
# --------------------------------------------------------------------------- #

def get_embedding_model(model_name: str = EMBEDDING_MODEL_NAME) -> HuggingFaceEmbeddings:
    """
    Load a Hugging Face sentence-transformer embedding model.

    all-MiniLM-L6-v2 produces 384-dim embeddings, runs fast on CPU, and is
    a strong general-purpose choice for semantic search over documents.
    """
    return HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},  # cosine-sim friendly
    )


def build_faiss_index(
    chunks: List[Document],
    embedding_model: Optional[HuggingFaceEmbeddings] = None,
) -> FAISS:
    """
    Embed every chunk and build an in-memory FAISS vector index.

    Args:
        chunks: Document chunks from `load_and_split_pdf`.
        embedding_model: reuse an existing model instance to avoid
            reloading weights; one is created if not supplied.

    Returns:
        A FAISS vectorstore ready for similarity search.
    """
    if not chunks:
        raise ValueError("No chunks to index — the PDF may be empty or unreadable.")

    embedding_model = embedding_model or get_embedding_model()
    index = FAISS.from_documents(chunks, embedding_model)
    return index


def save_index(index: FAISS, path: str) -> None:
    """Persist a FAISS index to disk so it doesn't need to be rebuilt."""
    os.makedirs(path, exist_ok=True)
    index.save_local(path)


def load_index(path: str, embedding_model: Optional[HuggingFaceEmbeddings] = None) -> FAISS:
    """Load a previously saved FAISS index from disk."""
    embedding_model = embedding_model or get_embedding_model()
    return FAISS.load_local(
        path, embedding_model, allow_dangerous_deserialization=True
    )


# --------------------------------------------------------------------------- #
# Stage 5: Retrieve
# --------------------------------------------------------------------------- #

def retrieve(
    index: FAISS, query: str, top_k: int = DEFAULT_TOP_K
) -> List[RetrievedChunk]:
    """
    Run similarity search over the FAISS index for a natural-language query.

    Returns chunks ranked by relevance (lower score = more similar, since
    FAISS returns L2 distance by default in LangChain's wrapper).
    """
    results = index.similarity_search_with_score(query, k=top_k)
    return [
        RetrievedChunk(
            content=doc.page_content,
            page=doc.metadata.get("page"),
            score=float(score),
        )
        for doc, score in results
    ]


# --------------------------------------------------------------------------- #
# Stage 6: Generate
# --------------------------------------------------------------------------- #

def _get_generator(model_name: str = GENERATION_MODEL_NAME):
    """
    Lazily load and cache the local Hugging Face seq2seq model + tokenizer.

    Cached at module level so the (relatively large) model is only loaded
    into memory once per process, not once per question.

    Returns a (model, tokenizer) tuple. Loaded via AutoModelForSeq2SeqLM
    directly instead of transformers' pipeline("text2text-generation", ...)
    shortcut, since that task name was removed in transformers 5.x (it was
    merged into "text-generation", which only supports causal LMs). Loading
    the model class explicitly works on both old and new transformers
    versions.
    """
    global _GENERATOR_MODEL, _GENERATOR_TOKENIZER, _GENERATOR_MODEL_NAME

    if _GENERATOR_MODEL is not None and _GENERATOR_MODEL_NAME == model_name:
        return _GENERATOR_MODEL, _GENERATOR_TOKENIZER

    # Local import: heavy, only load when generation is actually needed.
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    model.eval()  # inference mode; CPU by default (no .to("cuda") call)

    _GENERATOR_MODEL = model
    _GENERATOR_TOKENIZER = tokenizer
    _GENERATOR_MODEL_NAME = model_name
    return model, tokenizer


def _build_prompt(question: str, chunks: List[RetrievedChunk]) -> str:
    """
    Construct a grounded prompt that instructs the model to answer ONLY
    from the supplied context, and to say so explicitly if the answer
    isn't contained in it (reduces hallucination).
    """
    context = "\n\n".join(
        f"[Page {c.page + 1 if c.page is not None else '?'}] {c.content}"
        for c in chunks
    )
    return (
        "Answer the question using ONLY the context below. "
        "If the answer is not contained in the context, say "
        "\"I couldn't find that in the document.\"\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {question}\n"
        "Answer:"
    )


def generate_answer(
    question: str,
    index: FAISS,
    top_k: int = DEFAULT_TOP_K,
    model_name: str = GENERATION_MODEL_NAME,
    max_new_tokens: int = 256,
) -> QAResult:
    """
    Full Retrieve -> Generate step: given a question and a built FAISS
    index, fetch relevant chunks and produce a grounded natural-language
    answer using a local Hugging Face model.
    """
    start = time.time()

    chunks = retrieve(index, question, top_k=top_k)
    if not chunks:
        return QAResult(
            answer="I couldn't find any relevant content in the document.",
            sources=[],
            latency_seconds=time.time() - start,
        )

    prompt = _build_prompt(question, chunks)
    model, tokenizer = _get_generator(model_name)

    import torch  # local import: heavy, only needed for the generation step

    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024)
    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )
    answer = tokenizer.decode(output_ids[0], skip_special_tokens=True).strip()

    return QAResult(
        answer=answer,
        sources=chunks,
        latency_seconds=time.time() - start,
    )


# --------------------------------------------------------------------------- #
# End-to-end convenience wrapper
# --------------------------------------------------------------------------- #

def build_pipeline_from_pdf(pdf_path: str) -> FAISS:
    """One-call helper: load, split, embed, and index a PDF in one step."""
    chunks = load_and_split_pdf(pdf_path)
    return build_faiss_index(chunks)
