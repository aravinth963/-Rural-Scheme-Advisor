"""Lightweight Retrieval-Augmented Generation (RAG) engine for Rural Scheme Advisor.

Designed for fast startup and low RAM (<350 MB) on free CPU cloud deployments:
- BAAI/bge-small-en-v1.5 dense embeddings via FastEmbed ONNX (or ST fallback)
- Local persistent Qdrant vector search with metadata payload filtering
- Ultra-light query-focused grounded extractive synthesizer (zero PyTorch/API keys)
  with optional local Hugging Face LLM support when transformers+torch are installed.
"""

from __future__ import annotations

import importlib.util
import logging
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from qdrant_client import QdrantClient
from qdrant_client.models import FieldCondition, Filter, MatchValue

from src.ingest import (
    COLLECTION_NAME,
    EMBEDDING_MODEL_NAME,
    QDRANT_DB_DIR,
    QDRANT_LOCK,
    LocalEmbedder,
    load_embedder,
)
from src.ocr_processor import format_chunk_prefix

logger = logging.getLogger(__name__)

EXTRACTIVE_MODE_NAME = "Grounded Extractive RAG (Zero-LLM)"
PRIMARY_LLM_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
FALLBACK_LLM_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "have",
    "in", "is", "it", "of", "on", "or", "that", "the", "to", "was", "were", "what",
    "when", "where", "which", "who", "will", "with", "under", "about", "list",
    "summarize", "issued", "government", "order", "orders", "scheme", "schemes",
}

SYSTEM_PROMPT = """You are the Rural Scheme Advisor, an official AI assistant for the Tamil Nadu Rural Development and Panchayat Raj (RDPR) Department.

Answer the user's question accurately, clearly, and completely using ONLY the provided context.

Retrieved G.O. Context: {context}

User Question: {user_input}

Instructions:

Understand the user's intent and answer the actual question directly.
Carefully analyze all relevant information in the provided context before answering.
Combine information from multiple G.O. excerpts when necessary.
Provide complete and relevant explanations using simple, citizen-friendly language.
Cite factual statements inline using the format: [G.O. (Ms.) No. X | Page Y].
Never invent information, make assumptions, or use external knowledge.
If the context contains insufficient information, clearly state that. If only partial information is available, answer the available portion and identify what is missing.
Avoid irrelevant information, repetitive explanations, and incomplete answers.

Priority: Provide a direct, accurate, complete, and context-supported answer to the user's question rather than simply summarizing the retrieved documents."""


def format_system_prompt(context: str, user_input: str) -> str:
    """Safely populate the system prompt template with retrieved context and query."""
    return (
        SYSTEM_PROMPT.replace("{context}", context.strip())
        .replace("{user_input}", user_input.strip())
    )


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
    model_used: str = EXTRACTIVE_MODE_NAME
    filters_applied: Dict[str, Any] = field(default_factory=dict)
    has_context: bool = False


def optional_llm_available() -> bool:
    """Return True only if both `transformers` and `torch` are installed."""
    return (
        importlib.util.find_spec("transformers") is not None
        and importlib.util.find_spec("torch") is not None
    )


def get_default_llm_model() -> str:
    """Return configured engine mode (defaults to lightweight extractive mode)."""
    return os.environ.get("RSA_LLM_MODEL", EXTRACTIVE_MODE_NAME)


def load_qdrant_client(qdrant_dir: Path = QDRANT_DB_DIR) -> QdrantClient:
    """Open local persistent Qdrant storage (thread-safe for Streamlit)."""
    qdrant_dir = Path(qdrant_dir)
    qdrant_dir.mkdir(parents=True, exist_ok=True)
    return QdrantClient(
        path=str(qdrant_dir),
        force_disable_check_same_thread=True,
    )


def load_llm_pipeline(
    model_name: Optional[str] = None,
    allow_fallback: bool = True,
) -> Tuple[Any, str]:
    """Optionally load a local Hugging Face pipeline if transformers+torch exist."""
    target_model = model_name or get_default_llm_model()
    if target_model == EXTRACTIVE_MODE_NAME or not optional_llm_available():
        return None, EXTRACTIVE_MODE_NAME

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

    candidates = [target_model]
    if allow_fallback and target_model != FALLBACK_LLM_MODEL:
        candidates.append(FALLBACK_LLM_MODEL)

    has_cuda = torch.cuda.is_available()
    dtype = torch.float16 if has_cuda else torch.float32
    last_error: Optional[Exception] = None

    for candidate in candidates:
        try:
            logger.info("Loading optional local Hugging Face model: %s", candidate)
            tokenizer = AutoTokenizer.from_pretrained(candidate)
            model = AutoModelForCausalLM.from_pretrained(
                candidate,
                torch_dtype=dtype,
                low_cpu_mem_usage=True,
            )
            gen_pipe = pipeline(
                task="text-generation",
                model=model,
                tokenizer=tokenizer,
                device=0 if has_cuda else -1,
            )
            return gen_pipe, candidate
        except (MemoryError, RuntimeError, OSError) as exc:
            last_error = exc
            logger.warning("Failed to load %s (%s).", candidate, exc)

    logger.warning("Falling back to extractive mode after LLM error: %s", last_error)
    return None, EXTRACTIVE_MODE_NAME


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
        with QDRANT_LOCK:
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
    embedder: LocalEmbedder,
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

    query_vector = embedder.encode_query(query)
    query_filter = build_qdrant_filter(
        go_number=go_number,
        file_name=file_name,
        page=page,
        department=department,
    )

    with QDRANT_LOCK:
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


def _tokenize_keywords(text: str) -> set[str]:
    tokens = re.findall(r"[A-Za-z0-9.\-/]{2,}", text.lower())
    return {t for t in tokens if t not in STOPWORDS}


_ABBREV_PATTERN = re.compile(
    r"\b(G\.O|F\.No|No|Rs|Ms|Rt|Km|Dr|Smt|Thiru|Ref|Sub)\.",
    flags=re.IGNORECASE,
)


def _extract_candidate_sentences(chunk: RetrievedChunk) -> List[str]:
    """Normalize OCR line wraps inside paragraphs and split into clean statements."""
    raw = (chunk.raw_chunk or chunk.text or "").strip()
    raw = re.sub(r"^\[G\.O\.[^\]]+\]\s*", "", raw).strip()

    paragraphs = re.split(r"\n{2,}", raw)
    candidates: List[str] = []

    for para in paragraphs:
        flat = re.sub(r"\s*\n\s*", " ", para).strip()
        flat = re.sub(r"\s{2,}", " ", flat)
        if len(flat) < 40:
            continue
        if len(re.findall(r"[A-Za-z]{3,}", flat)) < 5:
            continue

        # Protect common G.O. abbreviations before splitting on sentence boundaries.
        masked = _ABBREV_PATTERN.sub(lambda m: f"{m.group(1)}<DOT>", flat)
        # Also protect decimal numbers / dates like 2.50 or 09.06.2026.
        masked = re.sub(r"(\d)\.(\d)", r"\1<DOT>\2", masked)

        pieces = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", masked)
        for piece in pieces:
            sent = piece.replace("<DOT>", ".").strip(" -|")
            if len(sent) >= 45 and len(sent.split()) >= 6:
                candidates.append(sent)

    return candidates


def _dot_product(a: List[float], b: List[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def synthesize_extractive_answer(
    query: str,
    chunks: List[RetrievedChunk],
    embedder: Optional[LocalEmbedder] = None,
    max_bullets: int = 5,
) -> str:
    """Build a crisp, zero-hallucination, citation-grounded answer without an LLM."""
    if not chunks:
        return (
            "No matching 2026 RDPR Government Order excerpts were found for your query "
            "and active sidebar filters. Try lowering the similarity threshold, clearing "
            "filters, or indexing additional G.O. PDFs."
        )

    query_keywords = _tokenize_keywords(query)
    scored_items: List[Tuple[float, str, RetrievedChunk]] = []

    all_candidates: List[Tuple[str, RetrievedChunk]] = []
    for chunk in chunks:
        for sent in _extract_candidate_sentences(chunk):
            all_candidates.append((sent, chunk))

    if not all_candidates:
        top = chunks[0]
        cite = format_chunk_prefix(top.go_number, top.page)
        snippet = re.sub(r"\s+", " ", top.raw_chunk).strip()[:450]
        return f"**Summary {cite}:** {snippet}"

    semantic_scores: List[float] = []
    if embedder is not None:
        query_vec = embedder.encode_query(query)
        sent_vecs = embedder.encode_texts([s for s, _ in all_candidates], batch_size=16)
        semantic_scores = [_dot_product(query_vec, sv) for sv in sent_vecs]
    else:
        semantic_scores = [c.score for _, c in all_candidates]

    for (sent, chunk), sem_score in zip(all_candidates, semantic_scores):
        sent_keywords = _tokenize_keywords(sent)
        overlap = len(query_keywords & sent_keywords)
        lexical_bonus = min(0.30, overlap / max(1, len(query_keywords)) * 0.30)
        # Boost concrete facts (monetary figures, percentages, quantities, dates, G.O. refs).
        fact_bonus = 0.06 if re.search(r"(?:Rs\.?|Crore|Lakh|Km|\d{2}\.\d{2}\.202\d)", sent, re.I) else 0.0
        combined = (0.70 * sem_score) + (0.15 * chunk.score) + lexical_bonus + fact_bonus
        scored_items.append((combined, sent, chunk))

    scored_items.sort(key=lambda item: item[0], reverse=True)

    selected: List[Tuple[str, RetrievedChunk]] = []
    seen_token_sets: List[set[str]] = []

    for _, sent, chunk in scored_items:
        tokens = _tokenize_keywords(sent)
        if not tokens:
            continue
        is_duplicate = any(
            len(tokens & prev) / max(1, min(len(tokens), len(prev))) >= 0.78
            for prev in seen_token_sets
        )
        if is_duplicate:
            continue
        selected.append((sent, chunk))
        seen_token_sets.append(tokens)
        if len(selected) >= max_bullets:
            break

    if not selected:
        selected = [(all_candidates[0][0], all_candidates[0][1])]

    lead_sent, lead_chunk = selected[0]
    lead_cite = format_chunk_prefix(lead_chunk.go_number, lead_chunk.page)

    lines = [f"**Direct Answer {lead_cite}**", lead_sent]

    if len(selected) > 1:
        lines.append("")
        lines.append("**Key Details from Indexed 2026 G.O.s**")
        for sent, chunk in selected[1:]:
            cite = format_chunk_prefix(chunk.go_number, chunk.page)
            lines.append(f"- {sent} {cite}")

    unique_orders: List[str] = []
    seen_orders = set()
    for chunk in chunks:
        key = (chunk.go_number, chunk.go_date, chunk.department)
        if key not in seen_orders:
            seen_orders.add(key)
            unique_orders.append(
                f"{chunk.go_number} (Dated: {chunk.go_date or '2026'} — {chunk.department})"
            )

    lines.append("")
    lines.append("**Referenced G.O.(s):** " + "; ".join(unique_orders))
    return "\n".join(lines)


def _generate_with_optional_llm(
    query: str,
    chunks: List[RetrievedChunk],
    llm_pipeline: Any,
    max_new_tokens: int = 380,
) -> str:
    """Run deterministic local LLM generation when optional pipeline is loaded."""
    tokenizer = llm_pipeline.tokenizer
    context_blocks = [
        f"--- Excerpt {i} ({c.file_name} | {c.department}) ---\n{c.text}"
        for i, c in enumerate(chunks, start=1)
    ]
    context_text = "\n\n".join(context_blocks)
    clean_query = query.strip()
    rendered_system_prompt = format_system_prompt(
        context=context_text,
        user_input=clean_query,
    )
    messages = [
        {"role": "system", "content": rendered_system_prompt},
        {"role": "user", "content": clean_query},
    ]

    if hasattr(tokenizer, "apply_chat_template"):
        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    else:
        prompt = f"{rendered_system_prompt}\n\nAssistant:\n"

    gen_kwargs: Dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "do_sample": False,
        "return_full_text": False,
    }
    if getattr(tokenizer, "eos_token_id", None) is not None:
        gen_kwargs["pad_token_id"] = tokenizer.eos_token_id

    outputs = llm_pipeline(prompt, **gen_kwargs)
    if outputs and isinstance(outputs, list):
        text = str(outputs[0].get("generated_text", "")).strip()
        if text:
            return text
    return ""


def answer_query(
    query: str,
    embedder: LocalEmbedder,
    qdrant_client: QdrantClient,
    llm_pipeline: Any = None,
    model_used: str = EXTRACTIVE_MODE_NAME,
    collection_name: str = COLLECTION_NAME,
    top_k: int = 4,
    score_threshold: float = 0.0,
    go_number: Optional[str] = None,
    file_name: Optional[str] = None,
    page: Optional[int] = None,
    department: Optional[str] = None,
    max_new_tokens: int = 380,
) -> RAGResponse:
    """End-to-end grounded RAG query: retrieve from Qdrant and synthesize answer."""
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

    answer = ""
    active_mode = model_used
    if llm_pipeline is not None and chunks:
        answer = _generate_with_optional_llm(
            query=query,
            chunks=chunks,
            llm_pipeline=llm_pipeline,
            max_new_tokens=max_new_tokens,
        )

    if not answer:
        active_mode = EXTRACTIVE_MODE_NAME
        answer = synthesize_extractive_answer(
            query=query,
            chunks=chunks,
            embedder=embedder,
        )

    return RAGResponse(
        answer=answer,
        citations=chunks,
        model_used=active_mode,
        filters_applied=applied_filters,
        has_context=bool(chunks),
    )
