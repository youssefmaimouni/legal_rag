import re
import os
import pickle
import json
from pathlib import Path
from tqdm import tqdm

import numpy as np
import faiss
import fitz
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

# =========================================================
# CONFIG
# =========================================================

DATA_ROOT = "data"
SAVE_DIR = "unified_rag"
EMBED_MODEL = "BAAI/bge-m3"

CHUNK_SIZE = 800
CHUNK_OVERLAP = 120

os.makedirs(SAVE_DIR, exist_ok=True)

# =========================================================
# TEXT EXTRACTION
# =========================================================

def extract_text_pypdf(pdf_path):
    text = ""
    try:
        reader = PdfReader(pdf_path)
        for page in reader.pages:
            t = page.extract_text()
            if t:
                text += t + "\n"
    except:
        pass
    return text


def extract_text_fitz(pdf_path):
    text = ""
    try:
        doc = fitz.open(pdf_path)
        for page in doc:
            text += page.get_text()
    except:
        pass
    return text


def extract_text(pdf_path):
    text = extract_text_pypdf(pdf_path)

    if len(text.strip()) < 50:
        text = extract_text_fitz(pdf_path)

    text = re.sub(r"\s+", " ", text)
    return text.strip()

# =========================================================
# SMART SPLIT
# =========================================================

# def smart_split(text, chunk_size=800, overlap=120):

#     if "المادة" in text:
#         pattern = r"(المادة\s+(?:\d+|[^\s]+))"
#     elif "الفصل" in text:
#         pattern = r"(الفصل\s+(?:\d+|[^\s]+))"
#     else:
#         return None

#     parts = re.split(pattern, text)
#     docs = []

#     for i in range(1, len(parts), 2):
#         title = parts[i].strip()
#         content = parts[i+1].strip()

#         article_value = title

#         full_text = title + "\n" + content

#         # 🔹 If small → keep as single doc
#         if len(full_text) <= chunk_size:
#             docs.append({
#                 "text": full_text,
#                 "article": article_value,
#                 "chunk_id": 0,
#                 "type": "article"
#             })

#         # 🔹 If large → split content but preserve title
#         else:
#             start = 0
#             chunk_id = 0

#             while start < len(content):
#                 end = start + chunk_size
#                 chunk_content = content[start:end]

#                 chunk_text = title + "\n" + chunk_content

#                 docs.append({
#                     "text": chunk_text,
#                     "article": article_value,
#                     "chunk_id": chunk_id,
#                     "type": "article_chunk"
#                 })

#                 chunk_id += 1
#                 start += chunk_size - overlap

#     return docs

def smart_split(text, chunk_size=800, overlap=120):

    # 🔹 Split only if article starts at beginning of line
    pattern = r'^\s*(المادة\s+\d+|الفصل\s+\d+)\s*'

    parts = re.split(pattern, text, flags=re.MULTILINE)

    if len(parts) < 3:
        return None

    docs = []

    for i in range(1, len(parts), 2):

        title = parts[i].strip()
        content = parts[i + 1].strip()

        article_value = title
        full_text = title + "\n" + content

        # 🔹 If small → keep as single doc
        if len(full_text) <= chunk_size:

            docs.append({
                "text": full_text,
                "article": article_value,
                "chunk_id": 0,
                "type": "article"
            })

        # 🔹 If large → split content but preserve title
        else:

            start = 0
            chunk_id = 0

            while start < len(content):

                end = start + chunk_size
                chunk_content = content[start:end]

                chunk_text = title + "\n" + chunk_content

                docs.append({
                    "text": chunk_text,
                    "article": article_value,
                    "chunk_id": chunk_id,
                    "type": "article_chunk"
                })

                chunk_id += 1
                start += chunk_size - overlap

    return docs

# =========================================================
# CHUNKING (Fallback)
# =========================================================

def chunk_text(text, chunk_size=800, overlap=120):

    chunks = []
    start = 0
    chunk_id = 0

    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]

        chunks.append({
            "text": chunk,
            "article": None,
            "chunk_id": chunk_id,
            "type": "chunk"
        })

        chunk_id += 1
        start += chunk_size - overlap

    return chunks

# =========================================================
# UNIFIED PROCESSOR (56 FOLDERS SUPPORTED)
# =========================================================

def process_all_folders(root_folder):

    docs = []
    root = Path(root_folder)

    for folder in root.iterdir():
        if not folder.is_dir():
            continue

        folder_name = folder.name
        print(f"📂 Processing folder: {folder_name}")

        for pdf_file in folder.rglob("*.pdf"):

            text = extract_text(pdf_file)

            if not text.strip():
                continue

            full_source = f"{folder_name}/{pdf_file.name}"

            # ---- Smart article split (with internal chunking) ----
            article_docs = smart_split(
                text,
                chunk_size=CHUNK_SIZE,
                overlap=CHUNK_OVERLAP
            )

            if article_docs:
                for art in article_docs:
                    docs.append({
                        "text": art["text"],
                        "source": full_source,
                        "folder": folder_name,
                        "file_name": pdf_file.name,
                        "article": art["article"],
                        "chunk_id": art["chunk_id"],   # ← important
                        "type": art["type"]            # article or article_chunk
                    })

            # ---- Fallback normal chunking ----
            else:
                chunks = chunk_text(
                    text,
                    chunk_size=CHUNK_SIZE,
                    overlap=CHUNK_OVERLAP
                )

                for ch in chunks:
                    docs.append({
                        "text": ch["text"],
                        "source": full_source,
                        "folder": folder_name,
                        "file_name": pdf_file.name,
                        "article": None,
                        "chunk_id": ch["chunk_id"],
                        "type": "chunk"
                    })

    return docs
# =========================================================
# BUILD INDEX
# =========================================================

print("🚀 Building Unified Moroccan Legal RAG")

all_docs = process_all_folders(DATA_ROOT)

print(f"✅ Total documents: {len(all_docs)}")
import random

random_docs = random.sample(all_docs, 5)

for i, doc in enumerate(random_docs, 1):
    print(f"\n📄 Document {i}")
    print("Source:", doc["source"])
    print("Folder:", doc["folder"])
    print("Type:", doc["type"])
    print("Article:", doc["article"])
    print("Text preview:", doc["text"][:300], "...")
    print("-" * 80)

# =========================================================
# EMBEDDING
# =========================================================

print("🔹 Loading embedding model...")
embedder = SentenceTransformer(EMBED_MODEL)

texts = [d["text"] for d in all_docs]

print("🔹 Encoding documents...")
embeddings = embedder.encode(
    texts,
    normalize_embeddings=True,
    batch_size=8,
    show_progress_bar=True
)

embeddings = np.array(embeddings).astype("float32")

# =========================================================
# FAISS INDEX (Cosine similarity)
# =========================================================

print("🔹 Building FAISS index...")
dimension = embeddings.shape[1]

index = faiss.IndexFlatIP(dimension)
index.add(embeddings)

# =========================================================
# SAVE EVERYTHING
# =========================================================

print("💾 Saving index and metadata...")

faiss.write_index(index, f"{SAVE_DIR}/faiss.index")

with open(f"{SAVE_DIR}/docs.pkl", "wb") as f:
    pickle.dump(all_docs, f)

meta = {
    "embedding_model": EMBED_MODEL,
    "dimension": dimension,
    "total_documents": len(all_docs),
    "chunk_size": CHUNK_SIZE,
    "overlap": CHUNK_OVERLAP
}

with open(f"{SAVE_DIR}/meta.json", "w", encoding="utf-8") as f:
    json.dump(meta, f, indent=2, ensure_ascii=False)

print("✅ UNIFIED MOROCCAN LEGAL RAG READY 🚀")