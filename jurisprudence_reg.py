#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Build FAISS index for Moroccan jurisprudence RAG
"""

import os
import pandas as pd
import numpy as np
import faiss
import pickle
from tqdm import tqdm
from sentence_transformers import SentenceTransformer

# ==========================
# CONFIG
# ==========================
DATA_PATH = "decisions_data.csv"
SAVE_DIR = "juris_rag"
MODEL_NAME = "BAAI/bge-m3"

os.makedirs(SAVE_DIR, exist_ok=True)

# ==========================
# LOAD DATA
# ==========================
df = pd.read_csv(DATA_PATH)

def build_text(row):
    parts = []

    if pd.notnull(row["resume_ar"]):
        parts.append("Résumé AR:\n" + row["resume_ar"])

    if pd.notnull(row["texte_integral"]):
        parts.append("Texte:\n" + row["texte_integral"][:1500])

    return "\n\n".join(parts)

docs = []

for _, row in df.iterrows():
    content = build_text(row)

    docs.append({
        "text": content,
        "numero_decision": row["numero_decision"],
        "juridiction": row["juridiction"],
        "date": row["date_decision"],
        "url": row["url"]
    })

print(f"✅ Loaded {len(docs)} documents")

# ==========================
# LOAD MODEL (GPU if available)
# ==========================
import torch

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"🚀 Using device: {device}")

embedder = SentenceTransformer(MODEL_NAME, device=device)

# ==========================
# CREATE EMBEDDINGS (BATCHED)
# ==========================
texts = [d["text"] for d in docs]

embeddings = embedder.encode(
    texts,
    batch_size=128 if device == "cuda" else 32,
    normalize_embeddings=True,
    show_progress_bar=True
)

embeddings = np.array(embeddings).astype("float32")

print("✅ Embeddings shape:", embeddings.shape)

# ==========================
# BUILD FAISS INDEX
# ==========================
index = faiss.IndexFlatIP(embeddings.shape[1])
index.add(embeddings)

print("✅ FAISS index built")

# ==========================
# SAVE EVERYTHING
# ==========================
faiss.write_index(index, os.path.join(SAVE_DIR, "faiss.index"))

with open(os.path.join(SAVE_DIR, "docs.pkl"), "wb") as f:
    pickle.dump(docs, f)

print("💾 Saved to:", SAVE_DIR)