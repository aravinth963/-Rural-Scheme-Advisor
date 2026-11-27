"""Streamlit web application for Rural Scheme Advisor (TN RDPR 2026 G.O.s)."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List

import streamlit as st

# Ensure project root is importable when invoked via `streamlit run app/app.py`.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ingest import (
    COLLECTION_NAME,
    EMBEDDING_MODEL_NAME,
    get_runtime_data_paths,
    ingest_single_pdf,
    load_embedder,
    load_registry,
)
from src.rag_engine import (
    EXTRACTIVE_MODE_NAME,
    FALLBACK_LLM_MODEL,
    PRIMARY_LLM_MODEL,
    RetrievedChunk,
    answer_query,
    load_llm_pipeline,
    load_qdrant_client,
    optional_llm_available,
)

SAMPLE_QUERIES = [
    "What is the Central and State share sanctioned under PM-JANMAN in G.O. (Ms.) No. 108?",
    "Which districts and road works are covered under PM-JANMAN (2025-26) Batch-I?",
    "What Head of Account and financial sanction details are specified in the 2026 G.O.?",
    "Summarize the eligibility, grants, and implementation guidelines in the indexed G.O.s.",
]


st.set_page_config(
    page_title="Rural Scheme Advisor | TN RDPR",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .hero-banner {
        background: linear-gradient(135deg, #1B5E20 0%, #2E7D32 100%);
        color: #FFFFFF;
        padding: 1.25rem 1.5rem;
        border-radius: 12px;
        margin-bottom: 1rem;
        box-shadow: 0 2px 8px rgba(27, 94, 32, 0.15);
    }
    .hero-banner h1 {
        margin: 0;
        font-size: 1.75rem;
        font-weight: 700;
        color: #FFFFFF;
    }
    .hero-banner p {
        margin: 0.35rem 0 0 0;
        font-size: 0.95rem;
        color: #E8F5E9;
    }
    .badge-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.5rem;
        margin-top: 0.75rem;
    }
    .tech-badge {
        background-color: rgba(255, 255, 255, 0.16);
        border: 1px solid rgba(255, 255, 255, 0.3);
        color: #FFFFFF;
        padding: 0.2rem 0.6rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 500;
    }
    .citation-card {
        background-color: #FFFFFF;
        border: 1px solid #D5E4D7;
        border-left: 4px solid #1B5E20;
        border-radius: 8px;
        padding: 0.85rem 1rem;
        margin-bottom: 0.65rem;
    }
    .citation-meta {
        font-size: 0.83rem;
        color: #2E5A33;
        font-weight: 600;
        margin-bottom: 0.35rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Connecting to local Qdrant vector store...")
def get_qdrant_client(qdrant_dir_str: str):
    return load_qdrant_client(Path(qdrant_dir_str))


@st.cache_resource(show_spinner="Loading lightweight BAAI/bge-small-en-v1.5 embeddings...")
def get_embedder():
    return load_embedder(EMBEDDING_MODEL_NAME, threads=2)


@st.cache_resource(show_spinner="Preparing response synthesizer...")
def get_llm(model_name: str):
    return load_llm_pipeline(model_name=model_name, allow_fallback=True)


def _render_citations(citations: List[Dict[str, Any] | RetrievedChunk]) -> None:
    if not citations:
        return
    with st.expander(f"Source Citations & Retrieved G.O. Excerpts ({len(citations)})", expanded=False):
        for idx, item in enumerate(citations, start=1):
            if isinstance(item, RetrievedChunk):
                data = {
                    "score": item.score,
                    "go_number": item.go_number,
                    "file_name": item.file_name,
                    "page": item.page,
                    "department": item.department,
                    "go_date": item.go_date,
                    "text": item.text,
                }
            else:
                data = item

            score_pct = f"{float(data.get('score', 0.0)):.3f}"
            st.markdown(
                f"""
                <div class="citation-card">
                    <div class="citation-meta">
                        #{idx} &nbsp;|&nbsp; {data.get('go_number', 'G.O.')} &nbsp;|&nbsp;
                        Page {data.get('page', '?')} &nbsp;|&nbsp;
                        File: <code>{data.get('file_name', '')}</code> &nbsp;|&nbsp;
                        Cosine Score: <code>{score_pct}</code>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.caption(
                f"Department: {data.get('department', 'RDPR')} | Date: {data.get('go_date', '2026')}"
            )
            st.text(data.get("text", ""))


def _serialize_citations(citations: List[RetrievedChunk]) -> List[Dict[str, Any]]:
    return [
        {
            "score": c.score,
            "go_number": c.go_number,
            "file_name": c.file_name,
            "page": c.page,
            "department": c.department,
            "subject": c.subject,
            "go_date": c.go_date,
            "text": c.text,
        }
        for c in citations
    ]


def main() -> None:
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "pending_prompt" not in st.session_state:
        st.session_state.pending_prompt = None

    runtime_raw_dir, runtime_proc_dir, runtime_qdrant_dir, runtime_registry_path = (
        get_runtime_data_paths()
    )
    registry = load_registry(runtime_registry_path)
    docs = registry.get("documents", [])

    departments = sorted({d.get("department", "RDPR") for d in docs if d.get("department")})
    go_numbers = sorted({d.get("go_number", "") for d in docs if d.get("go_number")})
    file_names = sorted({d.get("file_name", "") for d in docs if d.get("file_name")})

    with st.sidebar:
        st.header("Filter & Retrieval Controls")

        selected_dept = st.selectbox(
            "Department",
            options=["All"] + departments,
            index=0,
        )
        selected_go = st.selectbox(
            "G.O. Number",
            options=["All"] + go_numbers,
            index=0,
        )
        selected_file = st.selectbox(
            "Source PDF File",
            options=["All"] + file_names,
            index=0,
        )
        page_filter_val = st.number_input(
            "Page Number (0 = All pages)",
            min_value=0,
            max_value=500,
            value=0,
            step=1,
        )
        page_filter = int(page_filter_val) if page_filter_val > 0 else None

        st.divider()
        st.subheader("RAG Settings")
        model_options = [EXTRACTIVE_MODE_NAME]
        if optional_llm_available():
            model_options.extend([FALLBACK_LLM_MODEL, PRIMARY_LLM_MODEL])

        model_choice = st.selectbox(
            "Answer Engine",
            options=model_options,
            index=0,
            help="Grounded Extractive RAG uses ~250-350 MB RAM with instant CPU responses.",
        )
        top_k = st.slider("Top-K Excerpts", min_value=1, max_value=8, value=4)
        score_threshold = st.slider(
            "Min Cosine Similarity",
            min_value=0.0,
            max_value=0.8,
            value=0.2,
            step=0.05,
        )

        st.divider()
        st.subheader("Indexed 2026 G.O. Registry")
        col1, col2 = st.columns(2)
        col1.metric("Indexed G.O.s", registry.get("total_documents", 0))
        col2.metric("Indexed Chunks", registry.get("total_chunks", 0))

        if docs:
            with st.expander("View Indexed Documents", expanded=False):
                for d in docs:
                    st.markdown(
                        f"- **{d.get('go_number', 'G.O.')}** (`{d.get('file_name', '')}`)  \n"
                        f"  Pages: {d.get('pages', 0)} | Chunks: {d.get('chunks', 0)} | "
                        f"Method: {', '.join(d.get('extraction_methods', []))}"
                    )

        st.divider()
        st.subheader("Upload & Index G.O. PDFs")
        uploaded_files = st.file_uploader(
            "Add 2026 RDPR G.O. PDF(s)",
            type=["pdf"],
            accept_multiple_files=True,
            help="Supports both digital and scanned image-only PDFs (300 DPI eng+tam OCR).",
        )
        force_ocr = st.checkbox("Force 300 DPI Tesseract OCR", value=False)
        if st.button("Process & Index Uploaded PDFs", use_container_width=True, disabled=not uploaded_files):
            runtime_raw_dir.mkdir(parents=True, exist_ok=True)
            qdrant_client = get_qdrant_client(str(runtime_qdrant_dir))
            embedder = get_embedder()
            with st.spinner("Running 300 DPI OCR, chunking, and Qdrant indexing..."):
                for uploaded in uploaded_files:
                    target_path = runtime_raw_dir / Path(uploaded.name).name
                    target_path.write_bytes(uploaded.getbuffer())
                    ingest_single_pdf(
                        pdf_path=target_path,
                        embedder=embedder,
                        qdrant_client=qdrant_client,
                        processed_dir=runtime_proc_dir,
                        qdrant_dir=runtime_qdrant_dir,
                        registry_path=runtime_registry_path,
                        force_ocr=force_ocr,
                    )
            st.success(f"Indexed {len(uploaded_files)} PDF(s) into local Qdrant.")
            st.rerun()

        st.divider()
        if st.button("Clear Conversation", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

    st.markdown(
        """
        <div class="hero-banner">
            <h1>🌾 Rural Scheme Advisor</h1>
            <p>Tamil Nadu Rural Development &amp; Panchayat Raj (RDPR) Department — 2026 Government Orders Assistant</p>
            <div class="badge-row">
                <span class="tech-badge">Zero API Keys</span>
                <span class="tech-badge">FastEmbed ONNX (BGE-small 384-d)</span>
                <span class="tech-badge">Local Qdrant Cosine DB</span>
                <span class="tech-badge">Low-RAM Cloud Ready</span>
                <span class="tech-badge">300 DPI eng+tam OCR</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if registry.get("total_chunks", 0) == 0:
        st.info(
            "No 2026 G.O. PDFs are indexed yet. Upload PDFs from the left sidebar or place "
            "PDFs in `data/raw_pdfs/` and run `python -m src.ingest`."
        )

    st.caption("Quick Sample Queries:")
    q_cols = st.columns(2)
    for idx, sample_q in enumerate(SAMPLE_QUERIES):
        if q_cols[idx % 2].button(sample_q, key=f"sample_q_{idx}", use_container_width=True):
            st.session_state.pending_prompt = sample_q

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                if msg.get("meta_caption"):
                    st.caption(msg["meta_caption"])
                _render_citations(msg.get("citations", []))

    user_input = st.chat_input("Ask a question about Tamil Nadu RDPR 2026 Government Orders...")
    prompt = user_input or st.session_state.pending_prompt
    if st.session_state.pending_prompt:
        st.session_state.pending_prompt = None

    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            qdrant_client = get_qdrant_client(str(runtime_qdrant_dir))
            embedder = get_embedder()
            llm_pipe, active_model = get_llm(model_choice)

            with st.spinner("Searching 2026 G.O.s and synthesizing grounded response..."):
                result = answer_query(
                    query=prompt,
                    embedder=embedder,
                    qdrant_client=qdrant_client,
                    llm_pipeline=llm_pipe,
                    model_used=active_model,
                    collection_name=COLLECTION_NAME,
                    top_k=top_k,
                    score_threshold=score_threshold,
                    go_number=selected_go,
                    file_name=selected_file,
                    page=page_filter,
                    department=selected_dept,
                )

            st.markdown(result.answer)
            filter_summary = (
                ", ".join(f"{k}={v}" for k, v in result.filters_applied.items())
                if result.filters_applied
                else "None"
            )
            meta_caption = f"Engine: `{result.model_used}` | Active Filters: `{filter_summary}`"
            st.caption(meta_caption)
            _render_citations(result.citations)

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": result.answer,
                "meta_caption": meta_caption,
                "citations": _serialize_citations(result.citations),
            }
        )


if __name__ == "__main__":
    main()
