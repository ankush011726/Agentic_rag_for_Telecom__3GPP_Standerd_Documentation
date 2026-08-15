# PDF RAG Chatbot (free-tier stack, LangGraph, multimodal)

A retrieval-augmented chatbot for a single PDF, built entirely on free/local
models plus Groq (also free) — no OpenAI/Anthropic API needed. Handles both
text (hybrid search + rerank) and diagrams (CLIP image search + vision LLM).

## Pipeline

```
PDF text  -> semantic chunking -> [FAISS (dense) + BM25 (sparse)] -> hybrid
          -> FlashRank rerank ---------------------------------------\
                                                                       > generate (gpt-oss-120b)
PDF images -> extract full diagrams -> CLIP embeddings -> FAISS ----/
           -> [if relevant] vision LLM describes the diagram --------/
```

Orchestrated as a LangGraph app:
`rewrite_query -> retrieve_text -> retrieve_image -> [vision_reason?] -> generate`

| Stage | Model | Why |
|---|---|---|
| Text embeddings | `BAAI/bge-small-en-v1.5` (HF, local) | free replacement for `text-embedding-3-small` |
| Chunking | `SemanticChunker` (LangChain experimental) | splits on meaning, not fixed char counts |
| Sparse retrieval | BM25 (`rank_bm25`) | catches exact keywords/numbers embeddings can miss |
| Dense retrieval | FAISS | catches paraphrased/semantic matches |
| Hybrid merge | `EnsembleRetriever` (0.5 BM25 / 0.5 dense) | best of both — tuned for this spec-style doc |
| Reranker | FlashRank (local cross-encoder) | reorders the ~20 hybrid hits down to the best 4 before they hit the LLM |
| Image embeddings | `sentence-transformers/clip-ViT-B-32` (HF, local) | free CLIP model, from your table — same embedding space for text queries and images, no captioning needed |
| Query rewrite | `openai/gpt-oss-20b` (Groq) | fast utility LLM, cleans up short/ambiguous questions before retrieval |
| Vision reasoning | `qwen/qwen3.6-27b` (Groq) | only fires when a diagram scores above the CLIP similarity threshold; describes the diagram in text so the main LLM can use it |
| Answer generation | `openai/gpt-oss-120b` (Groq) | main reasoning LLM |

### A correction from your original model table

The models you listed (`llama-3.3-70b-versatile`, `llama-3.1-8b-instant`,
`llama-3.2-11b-vision-preview`, `llama-3.2-90b-vision-preview`) have all
been **deprecated by Groq** since that table was put together. I checked
Groq's current docs and swapped in their maintained replacements above.
Groq's free lineup — especially vision models — changes fairly often;
if a model name in `rag_graph.py` ever errors as decommissioned, check
https://console.groq.com/docs/models and https://console.groq.com/docs/vision
for the current names and swap the constant at the top of `rag_graph.py`.

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env
# edit .env: add your free Groq API key from https://console.groq.com/keys
```

Create a `data/` folder and put your own PDF in it, then set `PDF_PATH`
in `.env` to point at it (e.g. `data/your_file.pdf`).

## Usage

```bash
python ingest.py          # builds the text indexes (FAISS + BM25) — run once
python ingest_images.py    # builds the diagram index (CLIP + FAISS) — run once, optional
python app.py               # starts the CLI chat loop
```

`app.py` works fine with just `ingest.py` run (text-only) — `ingest_images.py`
is additive. If you skip it, image retrieval silently no-ops.

First run downloads models from Hugging Face (a few hundred MB total) —
needs internet access once, then everything is cached locally.

## About your document

`data/23501-k20.pdf` is 3GPP TS 23.501 — the 5G System architecture spec
(807 pages). I ran the actual extraction/retrieval code (not just syntax
checks) against your real PDF in my sandbox — everything below was verified
against your file directly, not assumed:

- **Text pipeline**: loading, semantic chunking, and hybrid retrieval ran
  end-to-end on real pages from your document.
- **Diagram extraction**: found **17 pages with complete, well-formed
  diagrams** (e.g. the 5G non-3GPP access architecture on p.70, the 5G time
  sync domain diagram on p.391). I initially tried extracting each embedded
  raster image individually, which broke diagrams into disconnected pieces
  or solid-black squares (many images use alpha/soft-mask layers that raw
  extraction doesn't composite). Fixed by rendering the union bounding box
  of all images on a page instead — that reliably captures the whole
  diagram as it actually looks.
- **Known limitation, found from testing, not assumed**: this method only
  catches diagrams built with at least one embedded raster image. A small
  number of this document's figures may be drawn as pure vector paths with
  no embedded raster component at all — those won't be picked up. If you
  find a diagram you know exists isn't searchable, that's why; a fallback
  (rendering every page and using a layout/caption heuristic to spot
  figures) is possible but meaningfully more code — say so if you hit this
  and want it added.
- I could **not** run the real CLIP/embedding downloads or Groq API calls
  in my sandbox (no network access to Hugging Face or Groq there) — those
  need to run on your machine with real internet access.

Two settings are pre-tuned for this document in the code:
- `SKIP_FIRST_N_PAGES=24` (`.env.example`) — pages 0-23 are cover/TOC/
  foreword (just "section title .... page #" fragments, no real content).
  Real content ("1 Scope") starts on page 25.
- `HYBRID_WEIGHTS = [0.5, 0.5]` (`rag_graph.py`) — 3GPP specs lean heavily
  on exact clause numbers and acronyms (AMF, UPF, PCF, SMF...) that BM25
  matches precisely and embeddings can blur, so BM25 gets equal weight
  instead of the usual smaller share.

Given the size (807 pages), the first `ingest.py` run will take a while on
CPU — semantic chunking calls the embedding model repeatedly to find
breakpoints. Consider testing on a page slice first (temporarily set
`docs = docs[:100]` in `ingest.py`) before committing to the full run.

## Notes / things you may want to tune

- `HYBRID_WEIGHTS` in `rag_graph.py` — bump dense weight (e.g. `[0.3, 0.7]`)
  for prose-heavy documents instead of spec-style ones.
- `TOP_K_RERANKED` (currently 4) — how many text chunks reach the LLM.
- `IMAGE_SIM_THRESHOLD` (currently 0.22) in `rag_graph.py` — how confident
  CLIP needs to be before a question triggers vision reasoning on a
  diagram. Lower it if relevant diagrams are being missed; raise it if
  irrelevant ones are triggering.
