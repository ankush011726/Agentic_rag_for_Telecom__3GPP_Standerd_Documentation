# Agentic RAG for Telecom — 3GPP Standards Documentation

A retrieval-augmented chatbot that answers questions over long, technical
telecom specification documents (built and tested against **3GPP TS 23.501**,
the 5G System architecture spec — 807 pages). It combines hybrid text
search, cross-encoder reranking, and CLIP-based diagram retrieval,
orchestrated as a LangGraph agent, with a Streamlit chat UI on top.

The entire stack runs on **free and local infrastructure** — no OpenAI or
Anthropic API keys required. Text and image embeddings run locally via
Hugging Face models; the only external calls are to Groq's free-tier LLM
API for query rewriting, answer generation, and vision reasoning.

## Why this project

Technical standards documents like 3GPP specs are long, dense, and full of
exact terminology (acronyms, clause numbers) that plain semantic search
often blurs together. This project explores a **hybrid retrieval design**
purpose-built for that kind of document: combining exact keyword matching
with semantic search, reranking results before they reach the LLM, and
extending retrieval to the document's diagrams — not just its text.

## Features

- **Hybrid text retrieval** — dense (FAISS) + sparse (BM25) search merged
  via `EnsembleRetriever`, so both paraphrased questions and exact
  clause/acronym lookups are covered.
- **Semantic chunking** — splits text on meaning-based breakpoints rather
  than fixed character counts, keeping each chunk topically coherent.
- **Cross-encoder reranking** — FlashRank reorders the top hybrid hits
  down to the most relevant few before they're sent to the LLM.
- **Multimodal diagram search** — extracts full diagrams from the PDF,
  embeds them with CLIP in the same vector space as text queries, and
  retrieves relevant diagrams without any captioning step.
- **Vision-grounded answers** — when a diagram is relevant to a question,
  a vision-capable LLM describes it in text so the main LLM can reason
  over it alongside retrieved passages.
- **Two interfaces** — a CLI chat loop and a Streamlit web UI, both built
  on the same underlying LangGraph pipeline.
- **Zero paid API dependency** — every model is either a free local
  Hugging Face model or served through Groq's free tier.

## Architecture

PDF text -> semantic chunking -> [FAISS (dense) + BM25 (sparse)] -> hybrid
-> FlashRank rerank ----------------------------------------
> generate
PDF images -> extract diagrams -> CLIP embeddings -> FAISS -----------/
-> [if relevant] vision LLM describes the diagram ---------/


Orchestrated as a LangGraph state machine:

rewrite_query -> retrieve_text -> retrieve_image -> [vision_reason?] -> generate


## Tech stack

| Component | Model / Library | Role |
|---|---|---|
| Text embeddings | `BAAI/bge-small-en-v1.5` (Hugging Face, local) | dense vector search |
| Chunking | `SemanticChunker` (LangChain Experimental) | meaning-based text splitting |
| Sparse retrieval | `rank_bm25` | exact keyword / clause-number matching |
| Dense retrieval | FAISS | semantic similarity search |
| Hybrid merge | `EnsembleRetriever` | combines dense + sparse results |
| Reranker | FlashRank (local cross-encoder) | reorders hits before generation |
| Image embeddings | `sentence-transformers/clip-ViT-B-32` (Hugging Face, local) | joint text-image embedding space |
| Query rewrite | `openai/gpt-oss-20b` (Groq) | cleans up short/ambiguous questions |
| Vision reasoning | `qwen/qwen3.6-27b` (Groq) | describes retrieved diagrams |
| Answer generation | `openai/gpt-oss-120b` (Groq) | main reasoning LLM |
| Orchestration | LangGraph | pipeline state machine |
| UI | Streamlit | browser-based chat interface |
| PDF parsing | `pypdf`, `pymupdf` | text extraction + diagram rendering |

## Getting started

### Prerequisites

- Python 3.11 or 3.12 (some pinned dependencies don't yet have
  precompiled Windows/macOS wheels for 3.13)
- A free [Groq API key](https://console.groq.com/keys)

### Installation

```bash
git clone https://github.com/ankush011726/Agentic_rag_for_Telecom__3GPP_Standerd_Documentation.git
cd Agentic_rag_for_Telecom__3GPP_Standerd_Documentation
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
python -m pip install -r requirements.txt
cp .env.example .env            # Windows: copy .env.example .env
```

Edit `.env` and add your Groq API key, plus the path to your PDF:

GROQ_API_KEY=your_groq_api_key_here
PDF_PATH=data/your_file.pdf
SKIP_FIRST_N_PAGES=0


Place your PDF in a `data/` folder at the project root.

### Build the indexes

```bash
python ingest.py            # text indexes (FAISS + BM25) — required
python ingest_images.py     # diagram index (CLIP + FAISS) — optional
```

`ingest_images.py` is additive — skip it if you don't need diagram
search; the app runs fine on text-only retrieval.

### Run it

```bash
python app.py                       # CLI chat loop
# or
streamlit run streamlit_app.py      # browser UI
```

Both interfaces share the same pipeline (`rag_graph.build_graph()`) and
show the same information: the answer, the source page numbers, and (when
relevant) the diagram that was retrieved.

## Project structure

.
├── app.py # CLI chat interface
├── streamlit_app.py # Streamlit web UI
├── ingest.py # builds text indexes (FAISS + BM25)
├── ingest_images.py # builds diagram index (CLIP + FAISS)
├── rag_graph.py # LangGraph pipeline definition
├── requirements.txt
├── .env.example
└── data/ # place your source PDF here (not committed)


## Design notes

- **Hybrid weighting** (`HYBRID_WEIGHTS` in `rag_graph.py`, default
  `[0.5, 0.5]`) is tuned toward BM25 for spec-style documents, since exact
  clause numbers and acronyms (AMF, UPF, PCF, SMF...) are things embedding
  models can blur together. For prose-heavy documents, shifting weight
  toward dense search (e.g. `[0.3, 0.7]`) is likely to perform better.
- **Diagram extraction** renders the union bounding box of all embedded
  raster images on a page, rather than extracting each embedded image
  individually — this reliably reconstructs a full diagram even when it's
  assembled from several separate image fragments plus vector-drawn lines.
  A known limitation: diagrams built entirely from vector paths with no
  embedded raster component at all won't be picked up by this method.
- **`IMAGE_SIM_THRESHOLD`** (`rag_graph.py`, default `0.22`) controls how
  confident CLIP needs to be before a question triggers vision reasoning
  on a retrieved diagram.

## Limitations & future improvements

- Diagram retrieval only catches figures with at least one embedded
  raster component; a layout/caption-based fallback for pure-vector
  figures is a possible extension.
- Groq's free-tier model lineup changes over time; if a model name in
  `rag_graph.py` errors as deprecated, check
  [Groq's model docs](https://console.groq.com/docs/models) and swap the
  relevant constant.
- Currently scoped to a single PDF per deployment; multi-document support
  would require namespacing the indexes.
- No automated test suite yet — a natural next step for hardening the
  retrieval and generation logic.
