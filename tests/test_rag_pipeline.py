"""
test_rag_pipeline.py
=====================
Unit tests for the parts of the RAG pipeline that don't require network
access to download models (PDF loading/chunking, prompt construction,
and FAISS mechanics using a lightweight injected embedding model).

Run with:
    pytest tests/test_rag_pipeline.py -v
"""

import os
import sys

import numpy as np
import pytest
from langchain_core.embeddings import Embeddings

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.rag_pipeline import (
    load_and_split_pdf,
    build_faiss_index,
    retrieve,
    _build_prompt,
    RetrievedChunk,
)

SAMPLE_PDF = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "sample_data",
    "test_document.pdf",
)


class HashEmbeddings(Embeddings):
    """Lightweight bag-of-words embedding for testing FAISS mechanics
    without downloading a real model from Hugging Face."""

    DIM = 256

    def _vec(self, text: str):
        v = np.zeros(self.DIM)
        for word in text.lower().split():
            v[hash(word) % self.DIM] += 1.0
        norm = np.linalg.norm(v)
        return (v / norm if norm > 0 else v).tolist()

    def embed_documents(self, texts):
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        return self._vec(text)


@pytest.fixture(scope="module")
def sample_chunks():
    assert os.path.exists(SAMPLE_PDF), (
        "Sample PDF not found — generate it first (see sample_data/)."
    )
    return load_and_split_pdf(SAMPLE_PDF)


def test_load_and_split_produces_chunks(sample_chunks):
    assert len(sample_chunks) > 0


def test_chunks_carry_page_metadata(sample_chunks):
    for chunk in sample_chunks:
        assert "page" in chunk.metadata
        assert isinstance(chunk.metadata["page"], int)


def test_chunk_size_respected(sample_chunks):
    # Allow a little slack since the splitter prefers breaking on
    # sentence/paragraph boundaries over hard-cutting mid-chunk-size.
    for chunk in sample_chunks:
        assert len(chunk.page_content) <= 1200


def test_faiss_index_builds(sample_chunks):
    index = build_faiss_index(sample_chunks, embedding_model=HashEmbeddings())
    assert index is not None


def test_retrieval_returns_requested_k(sample_chunks):
    index = build_faiss_index(sample_chunks, embedding_model=HashEmbeddings())
    results = retrieve(index, "What is FAISS?", top_k=2)
    assert len(results) == 2
    assert all(isinstance(r, RetrievedChunk) for r in results)


def test_retrieval_finds_relevant_chunk_by_keyword_overlap(sample_chunks):
    index = build_faiss_index(sample_chunks, embedding_model=HashEmbeddings())
    results = retrieve(index, "project budget dollars", top_k=1)
    assert "budget" in results[0].content.lower()


def test_prompt_includes_context_and_question():
    chunks = [RetrievedChunk(content="The sky is blue.", page=0, score=0.1)]
    prompt = _build_prompt("What color is the sky?", chunks)
    assert "The sky is blue." in prompt
    assert "What color is the sky?" in prompt
    assert "Page 1" in prompt


def test_prompt_handles_missing_page_metadata():
    chunks = [RetrievedChunk(content="Some text.", page=None, score=0.5)]
    prompt = _build_prompt("A question?", chunks)
    assert "[Page ?]" in prompt
