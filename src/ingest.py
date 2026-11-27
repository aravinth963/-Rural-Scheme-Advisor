"""Document chunking, embedding, and local Qdrant indexing for Rural Scheme Advisor.

Uses BAAI/bge-small-en-v1.5 (384-d normalized embeddings via lightweight FastEmbed ONNX,
with optional SentenceTransformer fallback) and Qdrant local persistent storage.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import logging
import math
import shutil
import sqlite3
import tempfile
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PointIdsList,
    PointStruct,
    VectorParams,
)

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
DEFAULT_SEPARATORS: Tuple[str, ...] = ("\n\n", "\n", ". ", " ", "")

QDRANT_LOCK = threading.RLock()


def _is_sqlite_writable(qdrant_dir: Path) -> bool:
    """Return True if SQLite files inside `qdrant_dir` can be written and committed."""
    if "/mount/src/" in str(qdrant_dir).replace("\\", "/"):
        return False
    probe_dir = qdrant_dir / ".write_probe"
    probe_db = probe_dir / "probe.sqlite"
    try:
        probe_dir.mkdir(parents=True, exist_ok=True)
        con = sqlite3.connect(str(probe_db))
        con.execute("CREATE TABLE IF NOT EXISTS t (id INTEGER PRIMARY KEY)")
        con.execute("INSERT OR REPLACE INTO t VALUES (1)")
        con.execute("DELETE FROM t WHERE id = 1")
        con.commit()
        con.close()
        return True
    except (OSError, sqlite3.Error):
        return False
    finally:
        shutil.rmtree(probe_dir, ignore_errors=True)


def get_runtime_data_paths() -> Tuple[Path, Path, Path, Path]:
    """Return writable `(raw_pdf_dir, processed_dir, qdrant_dir, registry_path)`.

    Locally, uses `data/` directly. On read-only or `/mount/src/` cloud hosts
    (like Streamlit Community Cloud), mirrors the pre-indexed `data/` seed into
    a writable `/tmp` workspace (excluding `.lock` files) so uploads and SQLite
    writes succeed reliably without lock/permission errors.
    """
    if _is_sqlite_writable(QDRANT_DB_DIR):
        return RAW_PDF_DIR, PROCESSED_DIR, QDRANT_DB_DIR, REGISTRY_PATH

    runtime_root = Path(tempfile.gettempdir()) / "rural_scheme_advisor_data"
    rt_raw = runtime_root / "raw_pdfs"
    rt_proc = runtime_root / "processed"
    rt_qdrant = runtime_root / "qdrant_db"
    rt_registry = runtime_root / "go_registry.json"

    with QDRANT_LOCK:
        runtime_root.mkdir(parents=True, exist_ok=True)
        rt_raw.mkdir(parents=True, exist_ok=True)
        rt_proc.mkdir(parents=True, exist_ok=True)

        if not rt_qdrant.exists():
            if QDRANT_DB_DIR.exists():
                shutil.copytree(
                    QDRANT_DB_DIR,
                    rt_qdrant,
                    ignore=shutil.ignore_patterns(".lock", "*.lock"),
                )
            else:
                rt_qdrant.mkdir(parents=True, exist_ok=True)

        if not rt_registry.exists() and REGISTRY_PATH.exists():
            shutil.copy2(REGISTRY_PATH, rt_registry)

    return rt_raw, rt_proc, rt_qdrant, rt_registry


class LocalEmbedder:
    """Unified lightweight embedding wrapper (FastEmbed ONNX primary, ST fallback)."""

    def __init__(
        self,
        model_name: str = EMBEDDING_MODEL_NAME,
        threads: int = 2,
    ) -> None:
        self.model_name = model_name
        self.threads = threads
        self.backend: str = ""
        self._model: Any = None

        if importlib.util.find_spec("fastembed") is not None:
            from fastembed import TextEmbedding

            logger.info("Loading FastEmbed ONNX model: %s (threads=%d)", model_name, threads)
            self._model = TextEmbedding(model_name=model_name, threads=threads)
            self.backend = "fastembed"
        elif importlib.util.find_spec("sentence_transformers") is not None:
            from sentence_transformers import SentenceTransformer

            logger.info("Loading SentenceTransformer fallback: %s", model_name)
            self._model = SentenceTransformer(model_name)
            self.backend = "sentence_transformers"
        else:
            raise ImportError(
                "No embedding backend found. Install `fastembed` (recommended) "
                "or `sentence-transformers`."
            )

    @staticmethod
    def _normalize(vec: Sequence[float]) -> List[float]:
        norm = math.sqrt(sum(float(x) * float(x) for x in vec))
        if norm <= 1e-12:
            return [float(x) for x in vec]
        return [float(x) / norm for x in vec]

    def encode_texts(self, texts: List[str], batch_size: int = 16) -> List[List[float]]:
        """Encode passages/sentences into 384-d L2-normalized vectors."""
        if not texts:
            return []

        if self.backend == "fastembed":
            vectors = list(self._model.embed(texts, batch_size=batch_size))
            return [self._normalize(v.tolist() if hasattr(v, "tolist") else v) for v in vectors]

        vectors = self._model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return [v.tolist() if hasattr(v, "tolist") else list(v) for v in vectors]

    def encode_query(self, query: str) -> List[float]:
        """Encode a search query with BGE query instruction into a normalized vector."""
        clean_q = query.strip()
        if not clean_q:
            return []

        if self.backend == "fastembed" and hasattr(self._model, "query_embed"):
            vec = next(iter(self._model.query_embed([clean_q])))
            return self._normalize(vec.tolist() if hasattr(vec, "tolist") else vec)

        prefixed = f"Represent this sentence for searching relevant passages: {clean_q}"
        return self.encode_texts([prefixed], batch_size=1)[0]


def load_embedder(
    model_name: str = EMBEDDING_MODEL_NAME,
    threads: int = 2,
) -> LocalEmbedder:
    """Create the lightweight local embedder."""
    return LocalEmbedder(model_name=model_name, threads=threads)


def split_text_recursive(
    text: str,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
    separators: Tuple[str, ...] = DEFAULT_SEPARATORS,
) -> List[str]:
    """Pure-Python recursive character text splitter (zero external dependencies)."""
    text = (text or "").strip()
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    def _split_piece(piece: str, sep_idx: int) -> List[str]:
        if len(piece) <= chunk_size:
            return [piece]
        if sep_idx >= len(separators):
            step = max(1, chunk_size - chunk_overlap)
            return [piece[i : i + chunk_size] for i in range(0, len(piece), step)]

        sep = separators[sep_idx]
        if sep == "":
            step = max(1, chunk_size - chunk_overlap)
            return [piece[i : i + chunk_size] for i in range(0, len(piece), step)]

        if sep not in piece:
            return _split_piece(piece, sep_idx + 1)

        raw_parts = piece.split(sep)
        atomic_parts: List[str] = []
        for idx, part in enumerate(raw_parts):
            candidate = part if idx == len(raw_parts) - 1 else part + sep
            if not candidate:
                continue
            if len(candidate) > chunk_size:
                atomic_parts.extend(_split_piece(candidate, sep_idx + 1))
            else:
                atomic_parts.append(candidate)

        merged: List[str] = []
        current = ""
        for part in atomic_parts:
            if not current:
                current = part
            elif len(current) + len(part) <= chunk_size:
                current += part
            else:
                chunk = current.strip()
                if chunk:
                    merged.append(chunk)
                # Preserve trailing overlap from previous chunk.
                tail = current[-chunk_overlap:] if chunk_overlap > 0 else ""
                while tail and len(tail) + len(part) > chunk_size:
                    tail = tail[max(1, len(tail) // 2) :]
                current = (tail + part) if (len(tail) + len(part) <= chunk_size) else part

        if current.strip():
            merged.append(current.strip())
        return merged

    return _split_piece(text, 0)


def build_chunks_from_document(
    document: ProcessedDocument,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> List[Dict[str, Any]]:
    """Split each page and prepend `[G.O. (Ms.) No. X | Page Y]` to every chunk."""
    chunks: List[Dict[str, Any]] = []
    meta = document.metadata

    for page in document.pages:
        if not page.text.strip():
            continue

        page_splits = split_text_recursive(
            page.text,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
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
    with QDRANT_LOCK:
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
    file_filter = Filter(
        must=[FieldCondition(key="file_name", match=MatchValue(value=file_name))]
    )
    with QDRANT_LOCK:
        existing_ids: List[Any] = []
        next_offset = None
        while True:
            records, next_offset = client.scroll(
                collection_name=collection_name,
                scroll_filter=file_filter,
                limit=256,
                offset=next_offset,
                with_payload=False,
                with_vectors=False,
            )
            existing_ids.extend(r.id for r in records)
            if next_offset is None or not records:
                break

        if not existing_ids:
            return

        client.delete(
            collection_name=collection_name,
            points_selector=PointIdsList(points=existing_ids),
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
    embedder: Optional[LocalEmbedder] = None,
    qdrant_client: Optional[QdrantClient] = None,
    processed_dir: Path = PROCESSED_DIR,
    qdrant_dir: Path = QDRANT_DB_DIR,
    registry_path: Path = REGISTRY_PATH,
    collection_name: str = COLLECTION_NAME,
    force_ocr: bool = False,
    dpi: int = DEFAULT_OCR_DPI,
    lang: str = DEFAULT_OCR_LANG,
    batch_size: int = 16,
) -> Dict[str, Any]:
    """OCR, clean, chunk, embed, and index a single G.O. PDF into local Qdrant."""
    pdf_path = Path(pdf_path)
    own_client = qdrant_client is None
    if own_client:
        qdrant_dir.mkdir(parents=True, exist_ok=True)
        qdrant_client = QdrantClient(
            path=str(qdrant_dir),
            force_disable_check_same_thread=True,
        )

    if embedder is None:
        embedder = load_embedder(EMBEDDING_MODEL_NAME)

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
            embeddings = embedder.encode_texts(texts, batch_size=batch_size)
            points = [
                PointStruct(
                    id=chunk["id"],
                    vector=vector,
                    payload=chunk["payload"],
                )
                for chunk, vector in zip(chunks, embeddings)
            ]
            with QDRANT_LOCK:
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
    embedder: Optional[LocalEmbedder] = None,
) -> Dict[str, Any]:
    """Ingest all PDFs from `input_dir` into Qdrant and refresh `go_registry.json`."""
    input_dir = Path(input_dir)
    pdf_files = sorted(input_dir.glob("*.pdf"))

    if rebuild and qdrant_dir.exists() and qdrant_client is None:
        shutil.rmtree(qdrant_dir)

    own_client = qdrant_client is None
    if own_client:
        qdrant_dir.mkdir(parents=True, exist_ok=True)
        qdrant_client = QdrantClient(
            path=str(qdrant_dir),
            force_disable_check_same_thread=True,
        )

    if embedder is None and pdf_files:
        embedder = load_embedder(EMBEDDING_MODEL_NAME)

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
