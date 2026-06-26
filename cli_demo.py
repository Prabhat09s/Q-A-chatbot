"""
cli_demo.py
===========
Command-line demo of the Document Q&A pipeline, useful for quick testing
or for running the pipeline in a headless / non-Streamlit environment.

Usage:
    python cli_demo.py path/to/document.pdf

Then type questions interactively. Type 'exit' or 'quit' to stop.
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils.rag_pipeline import build_pipeline_from_pdf, generate_answer


def main():
    if len(sys.argv) != 2:
        print("Usage: python cli_demo.py path/to/document.pdf")
        sys.exit(1)

    pdf_path = sys.argv[1]
    if not os.path.exists(pdf_path):
        print(f"Error: file not found: {pdf_path}")
        sys.exit(1)

    print(f"Loading and indexing '{pdf_path}'...")
    print("(First run downloads the embedding + generation models from "
          "Hugging Face — this can take a few minutes.)")
    index = build_pipeline_from_pdf(pdf_path)
    print("Index built. Ask away! (type 'exit' to quit)\n")

    while True:
        question = input("Q: ").strip()
        if question.lower() in {"exit", "quit"}:
            break
        if not question:
            continue

        result = generate_answer(question, index)
        print(f"A: {result.answer}")
        print(f"   ({result.latency_seconds:.2f}s, {len(result.sources)} sources)")
        for s in result.sources:
            page = f"p.{s.page + 1}" if s.page is not None else "p.?"
            print(f"    - [{page}] {s.content[:90]}...")
        print()


if __name__ == "__main__":
    main()
