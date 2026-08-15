"""
Multimodal LangGraph RAG pipeline.

Graph:

  rewrite_query
       -> retrieve_text   (hybrid: BM25 + FAISS via EnsembleRetriever, then
                            FlashRank rerank down to the best few chunks)
       -> retrieve_image   (CLIP: embed the query with CLIP's text encoder,
                            search the CLIP image FAISS index directly —
                            same embedding space as the images, no
                            captioning needed)
       -> [conditional] if the best image hit clears a similarity
          threshold: vision_reason (send that page's diagram to a vision
          LLM along with the question, get back a text description)
          else: skip straight to generate
       -> generate   (main LLM answers using text context + optional
          vision-derived diagram description)

Model choices — updated to Groq's CURRENT lineup. Your original table's
models (llama-3.3-70b-versatile, llama-3.1-8b-instant,
llama-3.2-11b-vision-preview) have all been deprecated by Groq since your
table was written; these are their maintained replacements as of Aug 2026:

  - Embeddings (text-only): BAAI/bge-small-en-v1.5        [HF, local]
  - Image embeddings:       sentence-transformers/clip-ViT-B-32 [HF, local]
  - Reranker:                FlashRank (ms-marco cross-encoder)  [local]
  - Router/Answering LLM:    openai/gpt-oss-120b            [Groq]
  - Fast utility LLM:        openai/gpt-oss-20b              [Groq]
  - Vision LLM:               qwen/qwen3.6-27b                 [Groq] (the
    only vision-capable model Groq currently serves — check
    https://console.groq.com/docs/vision if this errors, Groq's multimodal
    lineup changes often)
"""

import base64
import json
import os
import pickle
from pathlib import Path
from typing import List, Optional, TypedDict

from dotenv import load_dotenv
from langchain_community.document_compressors import FlashrankRerank
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain.retrievers import ContextualCompressionRetriever, EnsembleRetriever
from langgraph.graph import END, StateGraph

load_dotenv()

INDEX_DIR = Path("index_store")
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
CLIP_MODEL = "sentence-transformers/clip-ViT-B-32"

MAIN_LLM_MODEL = "openai/gpt-oss-120b"     # agent core / router LLM
UTILITY_LLM_MODEL = "openai/gpt-oss-20b"   # fast utility (query rewrite)
VISION_LLM_MODEL = "qwen/qwen3.6-27b"      # vision LLM (Groq's current one)

TOP_K_DENSE = 10
TOP_K_SPARSE = 10
TOP_K_RERANKED = 4
TOP_K_IMAGES = 1

# CLIP text-image cosine similarities for genuinely relevant matches
# typically land ~0.20-0.35. Tune this against your own document if image
# hits feel like false positives or you're missing obviously relevant ones.
IMAGE_SIM_THRESHOLD = 0.22

HYBRID_WEIGHTS = [0.5, 0.5]  # [bm25, dense] — tuned for spec-style docs
# dense with exact section numbers/acronyms. Shift toward dense (e.g.
# [0.3, 0.7]) for prose-heavy documents.


# --- State ---------------------------------------------------------------
class RAGState(TypedDict):
    question: str
    search_query: str
    documents: List[Document]
    image_hit: Optional[dict]
    vision_description: str
    answer: str


# --- Prompts ---------------------------------------------------------------
QUERY_REWRITE_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system",
         "Rewrite the user's question into a clear, standalone search query "
         "for retrieving relevant passages from a document. Keep it concise. "
         "Return ONLY the rewritten query, nothing else."),
        ("human", "{question}"),
    ]
)

ANSWER_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system",
         "You are a helpful assistant answering questions about a specific "
         "PDF document. Use ONLY the provided context to answer. If the "
         "answer is not contained in the context, say you don't know rather "
         "than guessing. When you use a fact, mention which page it came "
         "from, e.g. (p. 4)."),
        ("human", "Context:\n{context}\n\nQuestion: {question}"),
    ]
)


# --- Text retriever setup ---------------------------------------------------------------
def load_hybrid_reranked_retriever() -> ContextualCompressionRetriever:
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

    vectorstore = FAISS.load_local(
        str(INDEX_DIR / "faiss_index"),
        embeddings,
        allow_dangerous_deserialization=True,
    )
    dense_retriever = vectorstore.as_retriever(search_kwargs={"k": TOP_K_DENSE})

    with open(INDEX_DIR / "bm25.pkl", "rb") as f:
        bm25_retriever = pickle.load(f)
    bm25_retriever.k = TOP_K_SPARSE

    hybrid_retriever = EnsembleRetriever(
        retrievers=[bm25_retriever, dense_retriever],
        weights=HYBRID_WEIGHTS,
    )

    reranker = FlashrankRerank(top_n=TOP_K_RERANKED)
    return ContextualCompressionRetriever(
        base_compressor=reranker, base_retriever=hybrid_retriever
    )


# --- Image retriever setup ---------------------------------------------------------------
def load_image_index():
    """Returns (clip_model, faiss_index, metadata) or (None, None, None) if
    ingest_images.py hasn't been run / found no images."""
    index_path = INDEX_DIR / "image_index.faiss"
    meta_path = INDEX_DIR / "image_metadata.json"
    if not index_path.exists() or not meta_path.exists():
        return None, None, None

    import faiss
    from sentence_transformers import SentenceTransformer

    clip_model = SentenceTransformer(CLIP_MODEL)
    index = faiss.read_index(str(index_path))
    with open(meta_path) as f:
        metadata = json.load(f)
    return clip_model, index, metadata


def image_to_data_url(path: str) -> str:
    with open(path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode()
    return f"data:image/png;base64,{b64}"


# --- Graph ---------------------------------------------------------------
def build_graph():
    text_retriever = load_hybrid_reranked_retriever()
    clip_model, image_index, image_metadata = load_image_index()

    main_llm = ChatGroq(model=MAIN_LLM_MODEL, temperature=0)
    utility_llm = ChatGroq(model=UTILITY_LLM_MODEL, temperature=0)
    vision_llm = ChatGroq(model=VISION_LLM_MODEL, temperature=0) if clip_model else None

    def rewrite_query_node(state: RAGState) -> RAGState:
        chain = QUERY_REWRITE_PROMPT | utility_llm
        rewritten = chain.invoke({"question": state["question"]}).content.strip()
        return {**state, "search_query": rewritten or state["question"]}

    def retrieve_text_node(state: RAGState) -> RAGState:
        docs = text_retriever.invoke(state["search_query"])
        return {**state, "documents": docs}

    def retrieve_image_node(state: RAGState) -> RAGState:
        if clip_model is None:
            return {**state, "image_hit": None}

        query_emb = clip_model.encode(
            state["search_query"], convert_to_numpy=True, normalize_embeddings=True
        ).astype("float32").reshape(1, -1)
        scores, idxs = image_index.search(query_emb, TOP_K_IMAGES)
        best_score = float(scores[0][0])

        if best_score < IMAGE_SIM_THRESHOLD:
            return {**state, "image_hit": None}

        meta = image_metadata[idxs[0][0]]
        return {**state, "image_hit": {**meta, "score": best_score}}

    def route_after_image(state: RAGState) -> str:
        return "vision_reason" if state["image_hit"] else "generate"

    def vision_reason_node(state: RAGState) -> RAGState:
        hit = state["image_hit"]
        data_url = image_to_data_url(hit["path"])
        message = HumanMessage(
            content=[
                {
                    "type": "text",
                    "text": (
                        f"This diagram is from page {hit['page'] + 1} of a "
                        f"technical document. Question: {state['question']}\n\n"
                        "Describe what's relevant in this diagram to help "
                        "answer the question. Be specific about labels, "
                        "components, and relationships shown."
                    ),
                },
                {"type": "image_url", "image_url": {"url": data_url}},
            ]
        )
        response = vision_llm.invoke([message])
        return {**state, "vision_description": response.content}

    def generate_node(state: RAGState) -> RAGState:
        context = "\n\n".join(
            f"[Page {d.metadata.get('page', '?')}] {d.page_content}"
            for d in state["documents"]
        )
        if state.get("vision_description"):
            page = state["image_hit"]["page"] + 1
            context += f"\n\n[Diagram on page {page}]: {state['vision_description']}"

        chain = ANSWER_PROMPT | main_llm
        response = chain.invoke({"context": context, "question": state["question"]})
        return {**state, "answer": response.content}

    graph = StateGraph(RAGState)
    graph.add_node("rewrite_query", rewrite_query_node)
    graph.add_node("retrieve_text", retrieve_text_node)
    graph.add_node("retrieve_image", retrieve_image_node)
    graph.add_node("vision_reason", vision_reason_node)
    graph.add_node("generate", generate_node)

    graph.set_entry_point("rewrite_query")
    graph.add_edge("rewrite_query", "retrieve_text")
    graph.add_edge("retrieve_text", "retrieve_image")
    graph.add_conditional_edges(
        "retrieve_image",
        route_after_image,
        {"vision_reason": "vision_reason", "generate": "generate"},
    )
    graph.add_edge("vision_reason", "generate")
    graph.add_edge("generate", END)

    return graph.compile()
