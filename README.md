# 📄 Document Q&A Chatbot

A production-style **Retrieval-Augmented Generation (RAG)** pipeline that lets you upload a large PDF (tested with documents up to ~500 pages) and ask natural-language questions about it — answered with citations back to the source page.

Built entirely with open-source tooling and runs **100% locally** — no API key required.

| | |
|---|---|
| **Language** | Python 3.11 |
| **Orchestration** | LangChain |
| **Vector search** | FAISS |
| **Embeddings / LLM** | Hugging Face (`sentence-transformers`, `transformers`) |
| **UI** | Streamlit |

## How it works

```
PDF Upload
    │
    ▼
1. Load        — pypdf reads the PDF page by page
    │
    ▼
2. Split       — LangChain's RecursiveCharacterTextSplitter chunks each
                  page into overlapping ~1000-character segments
    │
    ▼
3. Embed       — each chunk is embedded with the Hugging Face
                  sentence-transformer `all-MiniLM-L6-v2` (384-dim vectors)
    │
    ▼
4. Index       — embeddings are stored in a FAISS vector index for
                  fast cosine-similarity search
    │
    ▼
5. Retrieve    — a user's question is embedded and matched against the
                  index to pull the top-k most relevant chunks
    │
    ▼
6. Generate    — the question + retrieved chunks are passed to a local
                  `google/flan-t5-base` model, which produces a grounded
                  answer (and refuses to answer if the context doesn't
                  contain the information)
    │
    ▼
Answer + source page citations, shown in a Streamlit chat UI
```

## Project structure

```
doc-qa-chatbot/
├── app/
│   └── app.py              # Streamlit UI
├── utils/
│   └── rag_pipeline.py     # Core RAG pipeline (load/split/embed/index/retrieve/generate)
├── tests/
│   └── test_rag_pipeline.py # Unit tests for the offline-testable pipeline stages
├── sample_data/
│   └── test_document.pdf   # Small sample PDF for trying things out
├── cli_demo.py              # Headless command-line demo (no UI needed)
├── requirements.txt
└── README.md
```

## Setup

Requires **Python 3.11** (3.10–3.12 also work).

```bash
# 1. Clone and enter the project
git clone <your-repo-url>
cd doc-qa-chatbot

# 2. Create a virtual environment
python3.11 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
```

The first time you run the app, it will download two models from Hugging Face
(`sentence-transformers/all-MiniLM-L6-v2` for embeddings and `google/flan-t5-base`
for generation — combined ~350MB). They're cached locally afterward, so every
subsequent run is fully offline.

## Running the app

### Streamlit UI

```bash
streamlit run app/app.py
```

Then open the printed local URL, upload a PDF, click **Build / Rebuild Index**, and start asking questions in the chat box. Each answer shows its source page(s) and retrieval relevance scores in an expandable "Sources" panel.

### Command-line demo

```bash
python cli_demo.py sample_data/test_document.pdf
```

Type questions interactively; type `exit` to quit.

## Running tests

```bash
pip install pytest
pytest tests/ -v
```

The test suite covers PDF loading/chunking correctness, page-metadata propagation, FAISS index construction, retrieval behavior, and prompt construction — using a lightweight injected embedding model so tests run instantly without needing model downloads.

## Design notes

- **Why FAISS over a hosted vector DB?** For a single-document Q&A use case, an in-memory FAISS index is fast to build, requires no external service, and can be persisted to disk with `save_local()` / `load_local()` for reuse across sessions.
- **Why `all-MiniLM-L6-v2`?** It's small (~80MB), runs fast on CPU, and produces strong general-purpose semantic embeddings — a good fit for sub-second retrieval over hundreds of pages without requiring a GPU.
- **Why a local generator instead of a hosted API?** Keeps the project free to run, fully offline-capable, and dependency-free on any external account/API key — while still demonstrating the full RAG generation step. The generator is swappable: any other `transformers` text-generation model, or a hosted API, can be dropped in by changing `GENERATION_MODEL_NAME` / the `_get_generator` function in `utils/rag_pipeline.py`.
- **Anti-hallucination guardrail**: the generation prompt explicitly instructs the model to answer only from retrieved context and to say so if the answer isn't present, rather than inventing one.

## Limitations

- `flan-t5-base` is a small model; answer quality on complex, multi-hop questions is noticeably weaker than a large hosted LLM. Swapping in a larger model (`flan-t5-large`, or a hosted API) will improve answer quality at the cost of speed/cost.
- Very large PDFs (500+ pages) take longer to embed on first index build since every chunk needs a forward pass through the embedding model; subsequent queries are fast since only the question needs embedding at query time.
- OCR is not included — scanned/image-only PDFs without a text layer won't extract text. Add an OCR step (e.g. `pytesseract`) for that use case.
