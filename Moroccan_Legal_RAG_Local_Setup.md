# 🇲🇦 Moroccan Legal RAG -- Run Locally Guide

## 1️⃣ Install Python

Check if Python is installed:

``` bash
python --version
```

If not installed, download Python 3.10+ from:
https://www.python.org/downloads/

During installation: - ✅ Check "Add Python to PATH"

------------------------------------------------------------------------

## 2️⃣ Project Structure

folder:

    moroccan_legal_rag/
    │
    ├── data/                ← put your 56 legal folders here
    ├── unified_rag/         ← index will be saved here
    └── build_rag.py         ← your script

------------------------------------------------------------------------

## 3️⃣ Create Virtual Environment (Recommended)

Inside project folder:

``` bash
py -3.11 -m venv .venv
```

Activate it:

### Windows:

``` bash
venv\Scripts\activate
```

### Mac/Linux:

``` bash
source venv/bin/activate
```

------------------------------------------------------------------------

## 4️⃣ Install Required Libraries

``` bash
pip install sentence-transformers faiss-cpu pypdf pymupdf tqdm numpy
```

If FAISS fails on Windows:

``` bash
pip install faiss-cpu --no-cache-dir
```

------------------------------------------------------------------------

## 5️⃣ Run the Script


From project folder:

``` bash
python build_rag.py
```

Expected output:

    🚀 Building Unified Moroccan Legal RAG
    📂 Processing folder: transport-routier
    ...
    🔹 Encoding documents...
    🔹 Building FAISS index...
    💾 Saving index and metadata...
    ✅ UNIFIED MOROCCAN LEGAL RAG READY 🚀

------------------------------------------------------------------------

## ⚡ Important Notes

### 💾 RAM Requirements

-   5k--15k chunks → OK on 8GB RAM\
-   20k--40k chunks → Recommended 16GB RAM

If memory issues occur, reduce embedding batch size:

``` python
batch_size=4
```

------------------------------------------------------------------------

### 🌐 First Run Downloads Model

The first time you run:

``` python
SentenceTransformer("BAAI/bge-m3")
```

It will download the model (\~1.3GB).\
Internet is required only once.

------------------------------------------------------------------------

## 6️⃣ Output Structure

After successful run:

    unified_rag/
    │
    ├── faiss.index
    ├── docs.pkl
    └── meta.json

Your RAG system is now fully portable and ready for:

-   🔎 Search system
-   🤖 Chatbot
-   🌍 Deployment
-   🏛 Large-scale legal system

------------------------------------------------------------------------

✅ **Your Local Moroccan Legal RAG is Ready**
