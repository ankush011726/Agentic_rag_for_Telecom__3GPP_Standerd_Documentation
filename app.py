"""
CLI chat loop for the PDF RAG chatbot.

Prerequisite: run `python ingest.py` once to build the indexes.

Run:
    python app.py
"""

from pathlib import Path

from rag_graph import build_graph

INDEX_DIR = Path("index_store")


def main():
    if not (INDEX_DIR / "faiss_index").exists() or not (INDEX_DIR / "bm25.pkl").exists():
        print(
            "No index found. Run 'python ingest.py' first to process your PDF."
        )
        return

    print("Loading models and indexes (first run downloads HF models, ~1-2 min)...")
    graph = build_graph()
    print("Ready! Ask questions about the PDF. Type 'exit' to quit.\n")

    while True:
        try:
            question = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            break

        if question.lower() in {"exit", "quit"}:
            break
        if not question:
            continue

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

        print(f"\nBot: {result['answer']}\n")
        pages = sorted({d.metadata.get("page", "?") for d in result["documents"]})
        print(f"Sources: page(s) {pages}")
        if result.get("image_hit"):
            print(f"Diagram used: page {result['image_hit']['page'] + 1}")
        print()


if __name__ == "__main__":
    main()
