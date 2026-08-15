"""
Ingestion pipeline for the PDF RAG chatbot.

Steps:
  1. Load the PDF (page-by-page, keeps page numbers as metadata).
  2. Semantic chunking: instead of fixed-size splitting, this groups sentences
     together based on embedding similarity, so each chunk stays topically
     coherent (better retrieval quality than naive char/token splitting).
  3. Build TWO indexes for hybrid search:
       - Dense: FAISS vector index over HuggingFace embeddings (semantic match)
       - Sparse: BM25 index (exact keyword / lexical match)
     Hybrid search combines both, which is more robust than either alone —
     dense catches paraphrases, BM25 catches exact terms/numbers/names that
     embeddings sometimes blur.

Run:
    python ingest.py
"""

import os
import pickle
from pathlib import Path

from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_community.retrievers import BM25Retriever
from langchain_experimental.text_splitter import SemanticChunker
from langchain_huggingface import HuggingFaceEmbeddings

load_dotenv()

# --- Config -------------------------------------------------------------
PDF_PATH = os.getenv("PDF_PATH", "data/document.pdf")
INDEX_DIR = Path("index_store")

# Free, local, text-only embedding model (from your substitution table)
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"

# Some documents (e.g. 3GPP specs) open with many pages of cover page /
# table of contents / foreword before real content starts. TOC pages are
# just "section title .... page number" fragments — they add noise and
# junk chunks to the index without answering any real question. Set this
# to skip them. For 23501-k20.pdf specifically, real content ("1 Scope")
# starts at page 25 (index 24).
SKIP_FIRST_N_PAGES = int(os.getenv("SKIP_FIRST_N_PAGES", "0"))


def load_pdf(pdf_path: str):
    if not Path(pdf_path).exists():
        raise FileNotFoundError(
            f"Could not find PDF at '{pdf_path}'. Set PDF_PATH in .env or "
            f"pass a valid path."
        )
    loader = PyPDFLoader(pdf_path)
    docs = loader.load()  # one Document per page, metadata includes "page"
    if SKIP_FIRST_N_PAGES:
        docs = docs[SKIP_FIRST_N_PAGES:]
    return docs


def semantic_split(docs, embeddings):
    """Split on semantic breakpoints rather than fixed character counts."""
    splitter = SemanticChunker(
        embeddings,
        breakpoint_threshold_type="percentile",
        breakpoint_threshold_amount=90,  # higher = fewer, larger chunks
    )
    return splitter.split_documents(docs)


def build_indexes(chunks, embeddings):
    INDEX_DIR.mkdir(exist_ok=True)

    # Dense (semantic) index
    vectorstore = FAISS.from_documents(chunks, embeddings)
    vectorstore.save_local(str(INDEX_DIR / "faiss_index"))

    # Sparse (lexical) index
    bm25 = BM25Retriever.from_documents(chunks)
    with open(INDEX_DIR / "bm25.pkl", "wb") as f:
        pickle.dump(bm25, f)

    return vectorstore, bm25


def main():
    print(f"[1/4] Loading PDF from '{PDF_PATH}' ...")
    docs = load_pdf(PDF_PATH)
    print(f"      -> {len(docs)} page(s) loaded")

    print(f"[2/4] Loading embedding model '{EMBEDDING_MODEL}' ...")
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

    print("[3/4] Running semantic chunking ...")
    chunks = semantic_split(docs, embeddings)
    print(f"      -> {len(chunks)} semantic chunk(s) created")

    print("[4/4] Building hybrid indexes (FAISS + BM25) ...")
    build_indexes(chunks, embeddings)
    print(f"      -> saved to '{INDEX_DIR}/'")

    print("\nDone. Run 'python app.py' to start chatting.")


if __name__ == "__main__":
    main()
