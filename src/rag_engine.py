"""Retrieval-Augmented Generation (RAG) engine for Rural Scheme Advisor.

Combines:
- BAAI/bge-small-en-v1.5 dense embeddings (384-d, normalized)
- Local persistent Qdrant vector search with metadata payload filtering
- Open, un-gated Hugging Face Qwen2.5 Instruct LLM via local transformers pipeline
  (zero API keys or HF_TOKEN required)
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
from qdrant_client import QdrantClient
from qdrant_client.models import FieldCondition, Filter, MatchValue
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

from src.ingest import COLLECTION_NAME, EMBEDDING_MODEL_NAME, QDRANT_DB_DIR

logger = logging.getLogger(__name__)

PRIMARY_LLM_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
FALLBACK_LLM_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
BGE_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "

SYSTEM_PROMPT = """You are the Rural Scheme Advisor, an official AI assistant for the Tamil Nadu Rural Development and Panchayat Raj (RDPR) Department.

Answer the user's question strictly using ONLY the provided 2026 Government Order (G.O.) excerpts.
Rules:
1. Base every statement on facts explicitly present in the provided G.O. excerpts. Do not invent schemes, eligibility criteria, subsidy amounts, dates, or G.O. numbers.
2. Cite sources inline using the exact bracketed format from the excerpts, such as [G.O. (Ms.) No. 42 | Page 1].
3. If the provided excerpts do not contain enough information to answer the question, state clearly: "The indexed 2026 RDPR Government Orders do not contain sufficient information to answer this question." and mention what was checked.
4. Keep the response clear, structured (bullet points when helpful), and concise for field officers and citizens."""


@dataclass
class RetrievedChunk:
    """A single retrieved G.O. chunk with Qdrant similarity score and metadata."""

    score: float
    go_number: str
    file_name: str
    page: int
    department: str
    subject: str
    go_date: str
    text: str
    raw_chunk: str


@dataclass
class RAGResponse:
    """Grounded RAG response with citations and execution metadata."""

    answer: str
    citations: List[RetrievedChunk] = field(default_factory=list)
    model_used: str = PRIMARY_LLM_MODEL
    filters_applied: Dict[str, Any] = field(default_factory=dict)
    has_context: bool = False


def get_default_llm_model() -> str:
    """Return configured default LLM model name (env override supported)."""
    return os.environ.get("RSA_LLM_MODEL", PRIMARY_LLM_MODEL)


def load_embedder(model_name: str = EMBEDDING_MODEL_NAME) -> SentenceTransformer:
    """Load the local sentence-transformers embedding model (no token required)."""
    return SentenceTransformer(model_name)


def load_qdrant_client(qdrant_dir: Path = QDRANT_DB_DIR) -> QdrantClient:
    """Open local persistent Qdrant storage."""
    qdrant_dir = Path(qdrant_dir)
    qdrant_dir.mkdir(parents=True, exist_ok=True)
    return QdrantClient(path=str(qdrant_dir))


def load_llm_pipeline(
    model_name: Optional[str] = None,
    allow_fallback: bool = True,
) -> Tuple[Any, str]:
    """Load an open, un-gated local Hugging Face text-generation pipeline.

    Falls back from `Qwen/Qwen2.5-1.5B-Instruct` to `Qwen/Qwen2.5-0.5B-Instruct`
    if memory limits are hit on constrained CPU hosts.
    """
    target_model = model_name or get_default_llm_model()
    candidates = [target_model]
    if allow_fallback and target_model != FALLBACK_LLM_MODEL:
        candidates.append(FALLBACK_LLM_MODEL)

    has_cuda = torch.cuda.is_available()
    dtype = torch.float16 if has_cuda else torch.float32
    last_error: Optional[Exception] = None

    for candidate in candidates:
        try:
            logger.info("Loading local Hugging Face model: %s", candidate)
            tokenizer = AutoTokenizer.from_pretrained(candidate)
            model = AutoModelForCausalLM.from_pretrained(
                candidate,
                torch_dtype=dtype,
                low_cpu_mem_usage=True,
            )
            device = 0 if has_cuda else -1
            gen_pipe = pipeline(
                task="text-generation",
                model=model,
                tokenizer=tokenizer,
                device=device,
            )
            return gen_pipe, candidate
        except (MemoryError, RuntimeError, OSError) as exc:
            last_error = exc
            logger.warning("Failed to load %s (%s). Trying fallback if available.", candidate, exc)

    raise RuntimeError(f"Unable to load any local Hugging Face LLM: {last_error}")


def build_qdrant_filter(
    go_number: Optional[str] = None,
    file_name: Optional[str] = None,
    page: Optional[int] = None,
    department: Optional[str] = None,
) -> Optional[Filter]:
    """Construct a Qdrant metadata payload Filter from optional UI selections."""
    conditions: List[FieldCondition] = []

    if go_number and go_number != "All":
        conditions.append(FieldCondition(key="go_number", match=MatchValue(value=go_number)))
    if file_name and file_name != "All":
        conditions.append(FieldCondition(key="file_name", match=MatchValue(value=file_name)))
    if page is not None and page > 0:
        conditions.append(FieldCondition(key="page", match=MatchValue(value=int(page))))
    if department and department != "All":
        conditions.append(FieldCondition(key="department", match=MatchValue(value=department)))

    return Filter(must=conditions) if conditions else None


def collection_has_points(
    client: QdrantClient,
    collection_name: str = COLLECTION_NAME,
) -> bool:
    """Return True if the target Qdrant collection exists and has indexed vectors."""
    try:
        collections = {c.name for c in client.get_collections().collections}
        if collection_name not in collections:
            return False
        count_res = client.count(collection_name=collection_name, exact=True)
        return int(count_res.count) > 0
    except Exception as exc:
        logger.warning("Could not inspect Qdrant collection '%s': %s", collection_name, exc)
        return False


def retrieve_chunks(
    query: str,
    embedder: SentenceTransformer,
    qdrant_client: QdrantClient,
    collection_name: str = COLLECTION_NAME,
    top_k: int = 4,
    score_threshold: float = 0.0,
    go_number: Optional[str] = None,
    file_name: Optional[str] = None,
    page: Optional[int] = None,
    department: Optional[str] = None,
) -> List[RetrievedChunk]:
    """Retrieve top-k matching G.O. chunks from local Qdrant with metadata filters."""
    if not query.strip() or not collection_has_points(qdrant_client, collection_name):
        return []

    formatted_query = f"{BGE_QUERY_INSTRUCTION}{query.strip()}"
    query_vector = embedder.encode(
        formatted_query,
        normalize_embeddings=True,
        show_progress_bar=False,
    ).tolist()

    query_filter = build_qdrant_filter(
        go_number=go_number,
        file_name=file_name,
        page=page,
        department=department,
    )

    if hasattr(qdrant_client, "query_points"):
        response = qdrant_client.query_points(
            collection_name=collection_name,
            query=query_vector,
            query_filter=query_filter,
            limit=top_k,
            with_payload=True,
        )
        points = response.points
    else:
        points = qdrant_client.search(
            collection_name=collection_name,
            query_vector=query_vector,
            query_filter=query_filter,
            limit=top_k,
            with_payload=True,
        )

    results: List[RetrievedChunk] = []
    for hit in points:
        score = float(getattr(hit, "score", 0.0) or 0.0)
        if score < score_threshold:
            continue
        payload = getattr(hit, "payload", None) or {}
        results.append(
            RetrievedChunk(
                score=score,
                go_number=str(payload.get("go_number", "Unknown G.O.")),
                file_name=str(payload.get("file_name", "Unknown File")),
                page=int(payload.get("page", 0) or 0),
                department=str(payload.get("department", "RDPR")),
                subject=str(payload.get("subject", "")),
                go_date=str(payload.get("go_date", "")),
                text=str(payload.get("text", "")),
                raw_chunk=str(payload.get("raw_chunk", payload.get("text", ""))),
            )
        )

    return results


def _build_prompt(tokenizer: Any, query: str, chunks: List[RetrievedChunk]) -> str:
    """Format grounded context and user question using the model chat template."""
    context_blocks = []
    for idx, chunk in enumerate(chunks, start=1):
        context_blocks.append(
            f"--- Excerpt {idx} (File: {chunk.file_name}, Dept: {chunk.department}) ---\n"
            f"{chunk.text}"
        )
    context_str = "\n\n".join(context_blocks)

    user_message = (
        f"Context from Tamil Nadu RDPR 2026 Government Orders:\n\n"
        f"{context_str}\n\n"
        f"Question: {query.strip()}\n\n"
        f"Provide a clear, grounded answer with [G.O. ... | Page ...] citations."
    )

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_message},
    ]

    if hasattr(tokenizer, "apply_chat_template"):
        try:
            return tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        except Exception as exc:
            logger.warning("apply_chat_template failed (%s); using plain prompt fallback.", exc)

    return f"System:\n{SYSTEM_PROMPT}\n\nUser:\n{user_message}\n\nAssistant:\n"


def generate_grounded_answer(
    query: str,
    chunks: List[RetrievedChunk],
    llm_pipeline: Any,
    model_used: str = PRIMARY_LLM_MODEL,
    max_new_tokens: int = 450,
) -> str:
    """Run deterministic local LLM generation over retrieved G.O. excerpts."""
    if not chunks:
        return (
            "No matching 2026 RDPR Government Order excerpts were found for your query "
            "and active sidebar filters. Try clearing filters or indexing additional G.O. PDFs."
        )

    tokenizer = llm_pipeline.tokenizer
    prompt = _build_prompt(tokenizer=tokenizer, query=query, chunks=chunks)

    pad_token_id = (
        tokenizer.eos_token_id
        if getattr(tokenizer, "eos_token_id", None) is not None
        else None
    )

    gen_kwargs: Dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "do_sample": False,
        "return_full_text": False,
    }
    if pad_token_id is not None:
        gen_kwargs["pad_token_id"] = pad_token_id

    outputs = llm_pipeline(prompt, **gen_kwargs)
    generated = ""
    if outputs and isinstance(outputs, list):
        generated = str(outputs[0].get("generated_text", "")).strip()

    if not generated:
        return (
            "The local model did not generate an answer. Please review the retrieved "
            "source excerpts below for exact details."
        )
    return generated


def answer_query(
    query: str,
    embedder: SentenceTransformer,
    qdrant_client: QdrantClient,
    llm_pipeline: Any,
    model_used: str = PRIMARY_LLM_MODEL,
    collection_name: str = COLLECTION_NAME,
    top_k: int = 4,
    score_threshold: float = 0.0,
    go_number: Optional[str] = None,
    file_name: Optional[str] = None,
    page: Optional[int] = None,
    department: Optional[str] = None,
    max_new_tokens: int = 450,
) -> RAGResponse:
    """End-to-end grounded RAG query: retrieve from Qdrant and generate answer."""
    applied_filters = {
        k: v
        for k, v in {
            "department": department if department and department != "All" else None,
            "go_number": go_number if go_number and go_number != "All" else None,
            "file_name": file_name if file_name and file_name != "All" else None,
            "page": int(page) if page is not None and page > 0 else None,
        }.items()
        if v is not None
    }

    if not collection_has_points(qdrant_client, collection_name):
        return RAGResponse(
            answer=(
                "The local Qdrant knowledge base is currently empty. Please place 2026 "
                "RDPR G.O. PDFs in `data/raw_pdfs/` and run `python -m src.ingest`, or "
                "upload PDFs using the sidebar uploader."
            ),
            citations=[],
            model_used=model_used,
            filters_applied=applied_filters,
            has_context=False,
        )

    chunks = retrieve_chunks(
        query=query,
        embedder=embedder,
        qdrant_client=qdrant_client,
        collection_name=collection_name,
        top_k=top_k,
        score_threshold=score_threshold,
        go_number=go_number,
        file_name=file_name,
        page=page,
        department=department,
    )

    answer = generate_grounded_answer(
        query=query,
        chunks=chunks,
        llm_pipeline=llm_pipeline,
        model_used=model_used,
        max_new_tokens=max_new_tokens,
    )

    return RAGResponse(
        answer=answer,
        citations=chunks,
        model_used=model_used,
        filters_applied=applied_filters,
        has_context=bool(chunks),
    )
