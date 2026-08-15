"""
Streamlit UI for the PDF RAG chatbot.

Wraps the same LangGraph pipeline used by app.py (rag_graph.build_graph) —
no separate backend needed, this runs the graph in-process.

Run:
    streamlit run streamlit_app.py
"""

from pathlib import Path

import streamlit as st

from rag_graph import build_graph

INDEX_DIR = Path("index_store")

st.set_page_config(
    page_title="5G-RAG · Spec Assistant",
    page_icon="\u25da",
    layout="centered",
)

# --- Design tokens ----------------------------------------------------------
# bg #0D1117 · panel #161B22 · panel-alt #1C232D · text #E6E8EB
# muted #8B96A5 · accent (signal blue) #4C8DFF · accent-warm (citation) #E8A33D
# border #232B36 · online dot #3DDC97
# Display/label face: IBM Plex Mono · Body face: Inter
CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=Inter:wght@400;500;600&display=swap');

:root {
  --bg: #0D1117;
  --panel: #161B22;
  --panel-alt: #1C232D;
  --text: #E6E8EB;
  --muted: #8B96A5;
  --accent: #4C8DFF;
  --warm: #E8A33D;
  --border: #232B36;
  --online: #3DDC97;
}

html, body, [class*="css"]  { font-family: 'Inter', sans-serif; }

.stApp { background: var(--bg); color: var(--text); }

/* Header bar */
.app-header {
  display: flex; align-items: center; justify-content: space-between;
  padding: 0.85rem 1.1rem; margin-bottom: 1.2rem;
  background: var(--panel); border: 1px solid var(--border); border-radius: 10px;
}
.app-header .brand {
  font-family: 'IBM Plex Mono', monospace; font-weight: 600; font-size: 0.95rem;
  color: var(--text); letter-spacing: 0.02em;
}
.app-header .brand span { color: var(--accent); }
.app-header .doc {
  font-family: 'IBM Plex Mono', monospace; font-size: 0.75rem; color: var(--muted);
}
.app-header .status {
  font-family: 'IBM Plex Mono', monospace; font-size: 0.72rem; color: var(--online);
  display: flex; align-items: center; gap: 0.35rem;
}
.app-header .dot {
  width: 6px; height: 6px; border-radius: 50%; background: var(--online);
  box-shadow: 0 0 6px var(--online);
}

/* Chat bubbles */
[data-testid="stChatMessage"] {
  background: var(--panel) !important;
  border: 1px solid var(--border) !important;
  border-radius: 10px !important;
}

/* Source chips */
.chip-row { display: flex; flex-wrap: wrap; gap: 0.4rem; margin-top: 0.6rem; }
.chip {
  font-family: 'IBM Plex Mono', monospace; font-size: 0.72rem;
  color: var(--warm); background: rgba(232, 163, 61, 0.08);
  border: 1px solid rgba(232, 163, 61, 0.35);
  padding: 0.15rem 0.55rem; border-radius: 999px;
}

/* Diagram card */
.fig-card {
  margin-top: 0.7rem; border: 1px dashed var(--border); border-radius: 8px;
  padding: 0.6rem; background: var(--panel-alt);
}
.fig-caption {
  font-family: 'IBM Plex Mono', monospace; font-size: 0.7rem; color: var(--muted);
  margin-top: 0.4rem; letter-spacing: 0.02em;
}

/* Input box */
[data-testid="stChatInput"] textarea {
  font-family: 'Inter', sans-serif;
}
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

st.markdown(
    """
    <div class="app-header">
      <div class="brand">&#9690; 5G-<span>RAG</span></div>
      <div class="doc">query://document.pdf</div>
      <div class="status"><span class="dot"></span>ready</div>
    </div>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner=False)
def load_graph():
    return build_graph()


def index_ready() -> bool:
    return (INDEX_DIR / "faiss_index").exists() and (INDEX_DIR / "bm25.pkl").exists()


if not index_ready():
    st.error(
        "No index found. Run `python ingest.py` first to process your PDF "
        "(and optionally `python ingest_images.py` for diagram search)."
    )
    st.stop()

if "messages" not in st.session_state:
    st.session_state.messages = []

with st.spinner("Loading models and indexes..."):
    graph = load_graph()

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant":
            if msg.get("pages"):
                chips = "".join(f'<span class="chip">p.{p}</span>' for p in msg["pages"])
                st.markdown(f'<div class="chip-row">{chips}</div>', unsafe_allow_html=True)
            if msg.get("image_path"):
                st.markdown('<div class="fig-card">', unsafe_allow_html=True)
                st.image(msg["image_path"])
                st.markdown(
                    f'<div class="fig-caption">FIG &mdash; p.{msg["image_page"]} '
                    f'&middot; sim {msg["image_score"]:.2f}</div></div>',
                    unsafe_allow_html=True,
                )

question = st.chat_input("Ask about the document...")

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            result = graph.invoke(
                {
                    "question": question,
                    "search_query": "",
                    "documents": [],
                    "image_hit": None,
                    "vision_description": "",
                    "answer": "",
                }
            )

        answer = result["answer"]
        pages = sorted({d.metadata.get("page", "?") for d in result["documents"]})
        image_hit = result.get("image_hit")

        st.markdown(answer)

        entry = {"role": "assistant", "content": answer, "pages": pages}

        if pages:
            chips = "".join(f'<span class="chip">p.{p}</span>' for p in pages)
            st.markdown(f'<div class="chip-row">{chips}</div>', unsafe_allow_html=True)

        if image_hit:
            st.markdown('<div class="fig-card">', unsafe_allow_html=True)
            st.image(image_hit["path"])
            caption = f'FIG &mdash; p.{image_hit["page"] + 1} &middot; sim {image_hit["score"]:.2f}'
            st.markdown(f'<div class="fig-caption">{caption}</div></div>', unsafe_allow_html=True)
            entry["image_path"] = image_hit["path"]
            entry["image_page"] = image_hit["page"] + 1
            entry["image_score"] = image_hit["score"]

    st.session_state.messages.append(entry)
