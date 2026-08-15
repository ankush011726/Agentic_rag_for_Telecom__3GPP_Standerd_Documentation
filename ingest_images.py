"""
Extracts full diagrams from the PDF and embeds them with CLIP.

"""

import json
import os
from pathlib import Path

import fitz  # pymupdf
import numpy as np
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

load_dotenv()

PDF_PATH = os.getenv("PDF_PATH", "data/document.pdf")
INDEX_DIR = Path("index_store")
IMAGES_DIR = INDEX_DIR / "images"

# Free, local CLIP model (from your substitution table)
CLIP_MODEL = "sentence-transformers/clip-ViT-B-32"

RENDER_ZOOM = 2          # ~144 dpi render of each diagram region
PAD_POINTS = 5           # small margin around the union bounding box
MIN_REGION_PT = 50       # skip tiny regions (icons/logos), in PDF points


def extract_diagrams(pdf_path: str):
    if not Path(pdf_path).exists():
        raise FileNotFoundError(f"Could not find PDF at '{pdf_path}'.")

    doc = fitz.open(pdf_path)
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    mat = fitz.Matrix(RENDER_ZOOM, RENDER_ZOOM)
    extracted = []  # list of (path, page_index)

    for page_index in range(len(doc)):
        page = doc[page_index]
        imgs = page.get_images(full=True)
        if not imgs:
            continue

        rects = []
        for img in imgs:
            xref = img[0]
            rects.extend(page.get_image_rects(xref))
        if not rects:
            continue

        union = rects[0]
        for r in rects[1:]:
            union |= r
        if union.width < MIN_REGION_PT or union.height < MIN_REGION_PT:
            continue

        union = fitz.Rect(
            union.x0 - PAD_POINTS, union.y0 - PAD_POINTS,
            union.x1 + PAD_POINTS, union.y1 + PAD_POINTS,
        ) & page.rect  # clip to page bounds

        pix = page.get_pixmap(matrix=mat, clip=union)
        fpath = IMAGES_DIR / f"page_{page_index}.png"
        pix.save(str(fpath))
        extracted.append((str(fpath), page_index))

    return extracted


def build_image_index(extracted):
    if not extracted:
        print("No diagrams found — nothing to index.")
        return

    print(f"Loading CLIP model '{CLIP_MODEL}' ...")
    model = SentenceTransformer(CLIP_MODEL)

    import faiss  # local import so extraction works even without faiss installed
    from PIL import Image

    embeddings = []
    metadata = []
    for fpath, page_index in extracted:
        img = Image.open(fpath).convert("RGB")
        emb = model.encode(img, convert_to_numpy=True, normalize_embeddings=True)
        embeddings.append(emb)
        metadata.append({"path": fpath, "page": page_index})

    embeddings = np.vstack(embeddings).astype("float32")
    index = faiss.IndexFlatIP(embeddings.shape[1])  # inner product == cosine sim (normalized vectors)
    index.add(embeddings)

    faiss.write_index(index, str(INDEX_DIR / "image_index.faiss"))
    with open(INDEX_DIR / "image_metadata.json", "w") as f:
        json.dump(metadata, f)

    print(f"Indexed {len(metadata)} diagram(s) -> {INDEX_DIR}/image_index.faiss")


def main():
    print(f"[1/2] Extracting diagrams from '{PDF_PATH}' ...")
    extracted = extract_diagrams(PDF_PATH)
    print(f"      -> {len(extracted)} diagram(s) extracted")

    print("[2/2] Embedding diagrams with CLIP and building FAISS index ...")
    build_image_index(extracted)

    print("\nDone. app.py will now also search over diagrams automatically.")


if __name__ == "__main__":
    main()

