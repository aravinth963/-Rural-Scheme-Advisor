# 🌾 Rural Scheme Advisor — Tamil Nadu RDPR (2026 G.O.s)

A lightweight, production-ready **Retrieval-Augmented Generation (RAG)** web application built with **Streamlit**, **Qdrant**, **PyMuPDF + Tesseract OCR (`eng+tam`)**, and **FastEmbed ONNX (`BAAI/bge-small-en-v1.5`)** for querying **2026 Government Orders (G.O.s)** issued by the **Tamil Nadu Rural Development and Panchayat Raj (RDPR) Department**.

> **100% Free, Zero API Keys & Free-Tier Cloud Ready:** No OpenAI/Groq/Gemini keys, no `HF_TOKEN`, and no heavy PyTorch/CUDA dependencies. Installs quickly on Python 3.11–3.14 and runs comfortably within Streamlit Community Cloud's 1 GB RAM free tier.

---

## Architecture

```mermaid
flowchart TD
    A["2026 RDPR G.O. PDFs<br/>(Scanned Image-Only & Digital)"] --> B["ocr_processor.py<br/>PyMuPDF 300 DPI + Tesseract (eng+tam)"]
    B --> C["OCR Artifact Cleaner<br/>G.0. -> G.O., (Ms.), Tamil+English NFC"]
    C --> D["data/processed/*.txt"]
    C --> E["ingest.py<br/>Pure-Python Recursive Splitter (800 / 150)"]
    E --> F["Chunk Prefixing<br/>[G.O. (Ms.) No. X | Page Y]"]
    F --> G["FastEmbed ONNX (BAAI/bge-small-en-v1.5)<br/>384-d Normalized Vectors (~67 MB)"]
    G --> H["Local Qdrant Vector DB<br/>(data/qdrant_db, Cosine Similarity)"]
    G --> I["data/go_registry.json<br/>(G.O. Metadata Index)"]
    J["User Query + Sidebar Filters<br/>(Department, G.O. No., File, Page)"] --> K["rag_engine.py<br/>Filtered Qdrant Retrieval + Semantic Sentence Synthesis"]
    H --> K
    K --> L["Streamlit UI (app/app.py)<br/>Grounded Answer + Expandable Citations"]
```

---

## Key Capabilities

- **Smooth Cloud Installation & Low Memory (~250–350 MB RAM):** Uses `fastembed` (ONNX Runtime CPU) instead of multi-gigabyte `torch` + `transformers` packages, avoiding Python wheel conflicts and free-tier OOM crashes.
- **Zero API Keys Required:** Runs 100% locally with quantized `BAAI/bge-small-en-v1.5` embeddings and semantic query-focused grounded synthesis.
- **Scanned Bilingual PDF OCR:** Renders image-only Tamil Nadu G.O. pages at **300 DPI** via `PyMuPDF` (`fitz`) and extracts English + Tamil text (`eng+tam`) using `pytesseract`.
- **Domain-Aware OCR Cleaning & Chunk Tagging:** Repairs common OCR artifacts (`G.0.` → `G.O.`, `N0.` → `No.`, `(M s.)` → `(Ms.)`), splits text (`chunk_size=800, chunk_overlap=150`), and prepends `[G.O. (Ms.) No. X | Page Y]` to every chunk prior to embedding.
- **Persistent Local Vector Search & Payload Filtering:** Stores 384-dimensional normalized vectors in local persistent **Qdrant** (`data/qdrant_db`) using Cosine Similarity and supports filtering by `department`, `go_number`, `file_name`, and `page`.
- **Verifiable Citations:** Every synthesized bullet cites `[G.O. ... | Page ...]` and displays expandable source cards with Cosine similarity scores and verbatim excerpts.

---

## Project Structure

```text
rural-scheme-advisor/
├── app/
│   └── app.py                  # Lightweight Streamlit UI with sidebar filters, chat interface, and citations
├── src/
│   ├── __init__.py
│   ├── ocr_processor.py        # PyMuPDF + Tesseract (eng+tam) 300 DPI OCR extractor & text cleaner
│   ├── ingest.py               # Pure-Python chunking, FastEmbed BGE-small embedding, and Qdrant indexing
│   └── rag_engine.py           # Filtered Qdrant retrieval + ultra-light grounded extractive synthesizer
├── data/
│   ├── raw_pdfs/               # Input G.O. PDFs
│   ├── processed/              # Extracted .txt files
│   ├── qdrant_db/              # Persistent local Qdrant vector store
│   └── go_registry.json        # Auto-generated metadata index of all processed G.O.s
├── packages.txt                # System-level dependencies for Streamlit Cloud (tesseract-ocr, eng, tam)
├── requirements.txt            # Lightweight Python dependencies (works on Python 3.11–3.14)
├── .streamlit/
│   └── config.toml             # Custom theme configuration
├── .gitignore                  # Ignores venv/, caches, .env (preserves data/qdrant_db)
└── README.md                   # Project documentation
```

---

## Local Setup & Usage

### 1. Install System Dependencies (Ubuntu / Debian)
```bash
sudo apt-get update && sudo apt-get install -y \
  tesseract-ocr \
  tesseract-ocr-eng \
  tesseract-ocr-tam
```

### 2. Create Virtual Environment & Install Lightweight Dependencies
```bash
python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Add 2026 RDPR Government Order PDFs & Run Ingestion
Place your 2026 Tamil Nadu RDPR G.O. PDFs into `data/raw_pdfs/`, then run:
```bash
python -m src.ingest
```

Useful CLI flags:
```bash
# Force 300 DPI Tesseract OCR on every page (even if embedded text exists)
python -m src.ingest --force-ocr

# Wipe and rebuild the local Qdrant DB and go_registry.json from scratch
python -m src.ingest --rebuild
```

### 4. Launch the Streamlit Application
```bash
streamlit run app/app.py
```

---

## Cloud Deployment (Streamlit Community Cloud)

1. Pre-index your 2026 G.O. PDFs locally (`python -m src.ingest`) and push `data/qdrant_db/`, `data/processed/`, and `data/go_registry.json` to GitHub.
2. In [Streamlit Community Cloud](https://share.streamlit.io/), deploy the repository with:
   - **Main file path:** `app/app.py`
   - **Python version (under Advanced settings):** `3.12` (also compatible with `3.11`, `3.13`, and `3.14`).
3. Streamlit automatically installs `packages.txt` (`tesseract-ocr`, `tesseract-ocr-eng`, `tesseract-ocr-tam`) and the lightweight `requirements.txt` (`streamlit`, `qdrant-client`, `fastembed`, `pymupdf`, `pytesseract`, `pillow`).

---

## Sample Queries

- *"What is the Central and State share sanctioned under PM-JANMAN in G.O. (Ms.) No. 108?"*
- *"Which districts and road works are covered under PM-JANMAN (2025-26) Batch-I?"*
- *"What Head of Account and financial sanction details are specified in the 2026 G.O.?"*
- *"Summarize the eligibility, grants, and implementation guidelines in the indexed G.O.s."*
