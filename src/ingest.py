"""Document chunking, embedding, and local Qdrant indexing for Rural Scheme Advisor.

Uses BAAI/bge-small-en-v1.5 (384-d normalized embeddings) and Qdrant local
persistent storage with Cosine Similarity and metadata payload filtering.
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from langchain_text_splitters import RecursiveCharacterTextSplitter
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PointStruct,
    VectorParams,
)
from sentence_transformers import SentenceTransformer

from src.ocr_processor import (
    DEFAULT_OCR_DPI,
    DEFAULT_OCR_LANG,
    ProcessedDocument,
    extract_pdf_pages,
    format_chunk_prefix,
    save_processed_text,
)

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_PDF_DIR = DATA_DIR / "raw_pdfs"
PROCESSED_DIR = DATA_DIR / "processed"
QDRANT_DB_DIR = DATA_DIR / "qdrant_db"
REGISTRY_PATH = DATA_DIR / "go_registry.json"

COLLECTION_NAME = "rdpr_go_2026"
EMBEDDING_MODEL_NAME = "BAAI/bge-small-en-v1.5"
EMBEDDING_DIM = 384
CHUNK_SIZE = 800
CHUNK_OVERLAP = 150


def get_text_splitter(
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> RecursiveCharacterTextSplitter:
    """Create the configured RecursiveCharacterTextSplitter."""
    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )


def build_chunks_from_document(
    document: ProcessedDocument,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> List[Dict[str, Any]]:
    """Split each page and prepend `[G.O. (Ms.) No. X | Page Y]` to every chunk."""
    splitter = get_text_splitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks: List[Dict[str, Any]] = []
    meta = document.metadata

    for page in document.pages:
        if not page.text.strip():
            continue

        page_splits = splitter.split_text(page.text)
        prefix = format_chunk_prefix(meta.go_number, page.page_number)

        for idx, raw_chunk in enumerate(page_splits):
            raw_clean = raw_chunk.strip()
            if not raw_clean:
                continue
            prefixed_text = f"{prefix}\n{raw_clean}"
            point_id = str(
                uuid.uuid5(
                    uuid.NAMESPACE_URL,
                    f"{meta.file_name}::p{page.page_number}::c{idx}",
                )
            )
            chunks.append(
                {
                    "id": point_id,
                    "text": prefixed_text,
                    "raw_chunk": raw_clean,
                    "payload": {
                        "go_number": meta.go_number,
                        "file_name": meta.file_name,
                        "page": page.page_number,
                        "department": meta.department,
                        "subject": meta.subject,
                        "go_date": meta.go_date,
                        "chunk_index": idx,
                        "extraction_method": page.extraction_method,
                        "text": prefixed_text,
                        "raw_chunk": raw_clean,
                    },
                }
            )

    return chunks


def ensure_qdrant_collection(
    client: QdrantClient,
    collection_name: str = COLLECTION_NAME,
    vector_size: int = EMBEDDING_DIM,
) -> None:
    """Create the Qdrant collection with Cosine similarity if missing."""
    existing = {c.name for c in client.get_collections().collections}
    if collection_name not in existing:
        client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
        )


def _delete_existing_file_points(
    client: QdrantClient,
    collection_name: str,
    file_name: str,
) -> None:
    """Remove previously indexed chunks for a file before re-upserting."""
    client.delete(
        collection_name=collection_name,
        points_selector=Filter(
            must=[FieldCondition(key="file_name", match=MatchValue(value=file_name))]
        ),
    )


def load_registry(registry_path: Path = REGISTRY_PATH) -> Dict[str, Any]:
    """Load `data/go_registry.json` or return an initialized structure."""
    if registry_path.exists():
        try:
            data = json.loads(registry_path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and "documents" in data:
                return data
        except (json.JSONDecodeError, OSError):
            logger.warning("Corrupted registry at %s; reinitializing.", registry_path)

    return {
        "collection_name": COLLECTION_NAME,
        "embedding_model": EMBEDDING_MODEL_NAME,
        "embedding_dimension": EMBEDDING_DIM,
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
        "last_updated": None,
        "total_documents": 0,
        "total_chunks": 0,
        "documents": [],
    }


def save_registry(
    entries: List[Dict[str, Any]],
    registry_path: Path = REGISTRY_PATH,
    collection_name: str = COLLECTION_NAME,
) -> Dict[str, Any]:
    """Write updated G.O. metadata index to `data/go_registry.json`."""
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    sorted_entries = sorted(entries, key=lambda item: item.get("file_name", ""))
    registry = {
        "collection_name": collection_name,
        "embedding_model": EMBEDDING_MODEL_NAME,
        "embedding_dimension": EMBEDDING_DIM,
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
        "last_updated": datetime.now(timezone.utc).isoformat(),
        "total_documents": len(sorted_entries),
        "total_chunks": sum(int(item.get("chunks", 0)) for item in sorted_entries),
        "documents": sorted_entries,
    }
    registry_path.write_text(
        json.dumps(registry, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return registry


def ingest_single_pdf(
    pdf_path: Path,
    embedder: Optional[SentenceTransformer] = None,
    qdrant_client: Optional[QdrantClient] = None,
    processed_dir: Path = PROCESSED_DIR,
    qdrant_dir: Path = QDRANT_DB_DIR,
    registry_path: Path = REGISTRY_PATH,
    collection_name: str = COLLECTION_NAME,
    force_ocr: bool = False,
    dpi: int = DEFAULT_OCR_DPI,
    lang: str = DEFAULT_OCR_LANG,
    batch_size: int = 32,
) -> Dict[str, Any]:
    """OCR, clean, chunk, embed, and index a single G.O. PDF into local Qdrant."""
    pdf_path = Path(pdf_path)
    own_client = qdrant_client is None
    if own_client:
        qdrant_dir.mkdir(parents=True, exist_ok=True)
        qdrant_client = QdrantClient(path=str(qdrant_dir))

    if embedder is None:
        embedder = SentenceTransformer(EMBEDDING_MODEL_NAME)

    try:
        document = extract_pdf_pages(
            pdf_path=pdf_path,
            dpi=dpi,
            lang=lang,
            force_ocr=force_ocr,
        )
        txt_path = save_processed_text(document, processed_dir=processed_dir)
        chunks = build_chunks_from_document(document)

        ensure_qdrant_collection(qdrant_client, collection_name=collection_name)
        _delete_existing_file_points(qdrant_client, collection_name, document.metadata.file_name)

        if chunks:
            texts = [c["text"] for c in chunks]
            embeddings = embedder.encode(
                texts,
                batch_size=batch_size,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            points = [
                PointStruct(
                    id=chunk["id"],
                    vector=vector.tolist(),
                    payload=chunk["payload"],
                )
                for chunk, vector in zip(chunks, embeddings)
            ]
            qdrant_client.upsert(collection_name=collection_name, points=points)

        methods = sorted({p.extraction_method for p in document.pages})
        try:
            rel_txt = str(txt_path.relative_to(PROJECT_ROOT))
        except ValueError:
            rel_txt = str(txt_path)

        doc_entry = {
            "file_name": document.metadata.file_name,
            "go_number": document.metadata.go_number,
            "department": document.metadata.department,
            "go_date": document.metadata.go_date,
            "subject": document.metadata.subject,
            "pages": document.metadata.page_count,
            "chunks": len(chunks),
            "extraction_methods": methods,
            "processed_text_file": rel_txt,
            "indexed_at": datetime.now(timezone.utc).isoformat(),
        }

        current_registry = load_registry(registry_path)
        existing_docs = [
            d
            for d in current_registry.get("documents", [])
            if d.get("file_name") != doc_entry["file_name"]
        ]
        existing_docs.append(doc_entry)
        save_registry(existing_docs, registry_path=registry_path, collection_name=collection_name)
        return doc_entry
    finally:
        if own_client and qdrant_client is not None:
            qdrant_client.close()


def ingest_directory(
    input_dir: Path = RAW_PDF_DIR,
    processed_dir: Path = PROCESSED_DIR,
    qdrant_dir: Path = QDRANT_DB_DIR,
    registry_path: Path = REGISTRY_PATH,
    collection_name: str = COLLECTION_NAME,
    force_ocr: bool = False,
    rebuild: bool = False,
    dpi: int = DEFAULT_OCR_DPI,
    lang: str = DEFAULT_OCR_LANG,
    qdrant_client: Optional[QdrantClient] = None,
    embedder: Optional[SentenceTransformer] = None,
) -> Dict[str, Any]:
    """Ingest all PDFs from `input_dir` into Qdrant and refresh `go_registry.json`."""
    input_dir = Path(input_dir)
    pdf_files = sorted(input_dir.glob("*.pdf"))

    if rebuild and qdrant_dir.exists() and qdrant_client is None:
        shutil.rmtree(qdrant_dir)

    own_client = qdrant_client is None
    if own_client:
        qdrant_dir.mkdir(parents=True, exist_ok=True)
        qdrant_client = QdrantClient(path=str(qdrant_dir))

    if embedder is None and pdf_files:
        embedder = SentenceTransformer(EMBEDDING_MODEL_NAME)

    try:
        ensure_qdrant_collection(qdrant_client, collection_name=collection_name)

        if rebuild and qdrant_client is not None:
            existing_cols = {c.name for c in qdrant_client.get_collections().collections}
            if collection_name in existing_cols:
                qdrant_client.delete_collection(collection_name=collection_name)
                ensure_qdrant_collection(qdrant_client, collection_name=collection_name)
            save_registry([], registry_path=registry_path, collection_name=collection_name)

        if not pdf_files:
            logger.warning("No PDF files found in %s", input_dir)
            return load_registry(registry_path)

        for pdf_path in pdf_files:
            logger.info("Ingesting %s ...", pdf_path.name)
            ingest_single_pdf(
                pdf_path=pdf_path,
                embedder=embedder,
                qdrant_client=qdrant_client,
                processed_dir=processed_dir,
                qdrant_dir=qdrant_dir,
                registry_path=registry_path,
                collection_name=collection_name,
                force_ocr=force_ocr,
                dpi=dpi,
                lang=lang,
            )

        return load_registry(registry_path)
    finally:
        if own_client and qdrant_client is not None:
            qdrant_client.close()


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Ingest Tamil Nadu RDPR 2026 G.O. PDFs into local Qdrant."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=RAW_PDF_DIR,
        help="Directory containing input G.O. PDF files (default: data/raw_pdfs).",
    )
    parser.add_argument(
        "--force-ocr",
        action="store_true",
        help="Force 300 DPI Tesseract OCR on every page even if embedded text exists.",
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Delete and rebuild the local Qdrant collection and registry from scratch.",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=DEFAULT_OCR_DPI,
        help="DPI used for rendering scanned PDF pages (default: 300).",
    )
    parser.add_argument(
        "--lang",
        type=str,
        default=DEFAULT_OCR_LANG,
        help="Tesseract language(s) for OCR (default: eng+tam).",
    )
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    args = _parse_args()
    registry = ingest_directory(
        input_dir=args.input_dir,
        force_ocr=args.force_ocr,
        rebuild=args.rebuild,
        dpi=args.dpi,
        lang=args.lang,
    )
    print(
        f"Ingestion complete: {registry['total_documents']} document(s), "
        f"{registry['total_chunks']} chunk(s) indexed in '{registry['collection_name']}'."
    )


if __name__ == "__main__":
    main()
