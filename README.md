# 🌾 Rural Scheme Advisor — Tamil Nadu RDPR (2026 G.O.s)

A production-ready, self-contained **Retrieval-Augmented Generation (RAG)** web application built with **Streamlit**, **Qdrant**, **PyMuPDF + Tesseract OCR (`eng+tam`)**, and **open-source Hugging Face models** for querying **2026 Government Orders (G.O.s)** issued by the **Tamil Nadu Rural Development and Panchayat Raj (RDPR) Department**.

> **100% Free & Self-Contained:** Zero API keys, zero `HF_TOKEN`, and zero paid LLM endpoints. All embeddings, vector search, OCR, and instruction-tuned LLM generation run locally.

---

## Architecture

```mermaid
flowchart TD
    A["2026 RDPR G.O. PDFs<br/>(Scanned Image-Only & Digital)"] --> B["ocr_processor.py<br/>PyMuPDF 300 DPI + Tesseract (eng+tam)"]
    B --> C["OCR Artifact Cleaner<br/>G.0. -> G.O., (Ms.), Tamil+English NFC"]
    C --> D["data/processed/*.txt"]
    C --> E["ingest.py<br/>RecursiveCharacterTextSplitter (800 / 150)"]
    E --> F["Chunk Prefixing<br/>[G.O. (Ms.) No. X | Page Y]"]
    F --> G["BAAI/bge-small-en-v1.5<br/>(384-d Normalized Embeddings)"]
    G --> H["Local Qdrant Vector DB<br/>(data/qdrant_db, Cosine Similarity)"]
    G --> I["data/go_registry.json<br/>(G.O. Metadata Index)"]
    J["User Query + Sidebar Filters<br/>(Department, G.O. No., File, Page)"] --> K["rag_engine.py<br/>Filtered Qdrant Retrieval"]
    H --> K
    K --> L["Qwen/Qwen2.5-1.5B-Instruct<br/>(0.5B Low-RAM Fallback, do_sample=False)"]
    L --> M["Streamlit UI (app/app.py)<br/>Grounded Answer + Expandable Citations"]
```

---

## Key Capabilities

- **Zero API Keys Required:** Uses open, un-gated Hugging Face models (`BAAI/bge-small-en-v1.5` and `Qwen/Qwen2.5-1.5B-Instruct` with automatic fallback to `Qwen/Qwen2.5-0.5B-Instruct` for low-RAM hosts).
- **Scanned Bilingual PDF OCR:** Renders image-only Tamil Nadu G.O. pages at **300 DPI** via `PyMuPDF` (`fitz`) and extracts English + Tamil text (`eng+tam`) using `pytesseract`.
- **Domain-Aware OCR Cleaning & Chunk Tagging:** Repairs common OCR artifacts (`G.0.` → `G.O.`, `N0.` → `No.`, `(M.s.)` → `(Ms.)`), splits text with `RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=150)`, and prepends `[G.O. (Ms.) No. X | Page Y]` to every chunk prior to embedding.
- **Persistent Local Vector Search & Payload Filtering:** Stores 384-dimensional normalized vectors in local persistent **Qdrant** (`data/qdrant_db`) using Cosine Similarity and supports filtering by `department`, `go_number`, `file_name`, and `page`.
- **Grounded Answers & Verifiable Citations:** Enforces deterministic decoding (`do_sample=False`) and renders expandable source cards showing the exact G.O. number, PDF filename, page number, Cosine similarity score, and retrieved excerpt.

---

## Project Structure

```text
rural-scheme-advisor/
├── app/
│   └── app.py                  # Full Streamlit UI with sidebar filters, chat/query interface, and expandable source citations
├── src/
│   ├── __init__.py
│   ├── ocr_processor.py        # PyMuPDF + Tesseract (eng+tam) 300 DPI OCR extractor & text cleaner
│   ├── ingest.py               # Chunking, BAAI/bge-small-en-v1.5 embedding, and Qdrant local indexing script
│   └── rag_engine.py           # Retrieval (with metadata filtering) + Hugging Face local LLM grounded generator
├── data/
│   ├── raw_pdfs/               # Place input G.O. PDFs here
│   ├── processed/              # Extracted .txt files saved here
│   └── go_registry.json        # Auto-generated metadata index of all processed G.O.s
├── packages.txt                # System-level dependencies for Streamlit Cloud deployment
├── requirements.txt            # Pinned Python dependencies
├── .streamlit/
│   └── config.toml             # Custom theme configuration for Streamlit UI
├── .gitignore                  # Ignores venv/, caches, .env (keeps data/qdrant_db deployable)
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

### 2. Create Virtual Environment & Install Python Dependencies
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

This generates:
- Cleaned page-wise text files in `data/processed/`
- Local persistent Cosine vector index in `data/qdrant_db/`
- Updated G.O. metadata index in `data/go_registry.json`

### 4. Launch the Streamlit Application
```bash
streamlit run app/app.py
```

You can also upload and index new G.O. PDFs directly from the sidebar inside the running web app.

---

## Cloud Deployment

### Option A: Streamlit Community Cloud
1. Pre-index your 2026 G.O. PDFs locally (`python -m src.ingest`) and commit `data/qdrant_db/`, `data/processed/`, and `data/go_registry.json` (`.gitignore` preserves `data/qdrant_db/`).
2. Push this repository to GitHub.
3. In [Streamlit Community Cloud](https://share.streamlit.io/), create a new app:
   - **Main file path:** `app/app.py`
   - Click **Advanced settings...** and set **Python version** to **`3.12`** (or `3.11`; Streamlit Cloud ignores `.python-version` and defaults to newer Python versions if not set here).
   - Streamlit automatically installs `packages.txt` (`tesseract-ocr`, `tesseract-ocr-eng`, `tesseract-ocr-tam`) and the CPU-only PyTorch wheels from `requirements.txt`.
4. For 1 GB free-tier containers, select `Qwen/Qwen2.5-0.5B-Instruct` in the sidebar (or set environment variable `RSA_LLM_MODEL=Qwen/Qwen2.5-0.5B-Instruct`).

### Option B: Hugging Face Spaces (Streamlit SDK)
1. Create a new Space with **SDK: Streamlit** (CPU Basic 16 GB RAM comfortably runs `Qwen/Qwen2.5-1.5B-Instruct`).
2. Push this repository to the Space remote.
3. Set `app_file: app/app.py` in your Space configuration or add a Space README frontmatter block pointing to `app/app.py`.

---

## Sample Queries

- *"What are the eligibility criteria and assistance amount under Kalaignar Kanavu Illam in 2026 G.O.s?"*
- *"Summarize the 2026 MGNREGS wage rate and permissible rural infrastructure works."*
- *"What grants or fund allocation guidelines are issued for Village Panchayats?"*
- *"List the key implementation timelines and monitoring officers mentioned in the G.O."*

---

## Troubleshooting

- **Slow first query on CPU:** The first query downloads `BAAI/bge-small-en-v1.5` (~130 MB) and `Qwen/Qwen2.5-1.5B-Instruct` (~3 GB) from Hugging Face Hub without authentication and caches them in memory via `@st.cache_resource`. Subsequent queries reuse the cached models.
- **Low-memory container errors:** Set `RSA_LLM_MODEL=Qwen/Qwen2.5-0.5B-Instruct` or switch to the `0.5B` option in the sidebar; `rag_engine.py` also falls back automatically on memory errors.
- **Tamil OCR missing locally:** Verify `tesseract --list-langs` includes `eng` and `tam`. If `tam` is absent, `ocr_processor.py` logs a warning and falls back to `eng`.
