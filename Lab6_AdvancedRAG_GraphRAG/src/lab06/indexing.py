"""PDF/text ingestion, PyMuPDF OCR fallback, chunking, embedding and persistence."""
import json
import math
from pathlib import Path


def normalize(vector):
    if not vector or any(not math.isfinite(float(x)) for x in vector):
        raise ValueError("Embedding must be nonempty and finite")
    norm = math.sqrt(sum(float(x) ** 2 for x in vector))
    if norm == 0:
        raise ValueError("Embedding must be nonzero")
    return [float(x) / norm for x in vector]


def read_documents(data_dir, max_pages=3, ocr_enabled=True, ocr_min_chars=60,
                   ocr_dpi=200, ocr_language="eng"):
    root = Path(data_dir)
    docs, warnings = [], []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        if path.suffix.lower() in {".md", ".txt"}:
            text = path.read_text(encoding="utf-8").strip()
            if text:
                docs.append({"source": path.relative_to(root).as_posix(), "text": text})
        elif path.suffix.lower() == ".pdf":
            try:
                import pymupdf
            except ImportError as exc:
                raise RuntimeError("Install PyMuPDF with: python -m pip install -e .") from exc
            try:
                with pymupdf.open(path) as pdf:
                    pages = pdf[:max_pages] if max_pages else pdf
                    for page_number, page in enumerate(pages, 1):
                        text = page.get_text("text", sort=True).strip()
                        ocr_used = False
                        if ocr_enabled and len(text) < ocr_min_chars:
                            try:
                                text_page = page.get_textpage_ocr(
                                    language=ocr_language, dpi=ocr_dpi, full=True
                                )
                                ocr_text = page.get_text(
                                    "text", textpage=text_page, sort=True
                                ).strip()
                                if len(ocr_text) > len(text):
                                    text, ocr_used = ocr_text, True
                                else:
                                    warnings.append(
                                        f"{path.name} page {page_number}: OCR did not yield more text"
                                    )
                            except Exception as exc:
                                warnings.append(
                                    f"{path.name} page {page_number}: OCR unavailable or failed: {exc}"
                                )
                        if text:
                            docs.append({
                                "source": path.relative_to(root).as_posix(),
                                "page": page_number,
                                "text": text,
                                "ocr_used": ocr_used,
                            })
                        else:
                            warnings.append(
                                f"{path.name} page {page_number}: no extractable text"
                            )
                    if max_pages and pdf.page_count > max_pages:
                        warnings.append(
                            f"{path.name}: indexed first {max_pages} of {pdf.page_count} pages"
                        )
            except Exception as exc:
                warnings.append(f"{path.name}: PDF could not be opened: {exc}")
    return docs, warnings


def chunk_text(text, size, overlap):
    if size < 1 or not 0 <= overlap < size:
        raise ValueError("Require size > overlap >= 0")
    words = text.split()
    step = size - overlap
    return [" ".join(words[i:i + size]) for i in range(0, len(words), step)]


def build_index(data_dir, index_path, provider, size=420, overlap=60,
                max_pages=3, max_chunks=240, max_chunks_per_source=10,
                ocr_enabled=True, ocr_min_chars=60, ocr_dpi=200, ocr_language="eng"):
    if max_chunks < 1 or max_chunks_per_source < 1:
        raise ValueError("max_chunks and max_chunks_per_source must be positive")
    if max_pages is not None and max_pages < 1:
        raise ValueError("max_pages must be positive or None")
    documents, warnings = read_documents(
        data_dir, max_pages, ocr_enabled, ocr_min_chars, ocr_dpi, ocr_language
    )
    chunks, per_source = [], {}
    for doc in documents:
        for number, body in enumerate(chunk_text(doc["text"], size, overlap)):
            source = doc["source"]
            per_source[source] = per_source.get(source, 0)
            if per_source[source] >= max_chunks_per_source:
                break
            page = f"p{doc['page']}" if doc.get("page") else "text"
            chunks.append({
                "chunk_id": f"{source}#{page}-{number}",
                "source": source,
                "page": doc.get("page"),
                "text": body,
                "ocr_used": doc.get("ocr_used", False),
            })
            per_source[source] += 1
    if len(chunks) > max_chunks:
        warnings.append(
            f"Index cap kept {max_chunks} of {len(chunks)} chunks; some sources may be omitted"
        )
        chunks = chunks[:max_chunks]
    if not chunks:
        raise ValueError(f"No readable text documents found in {data_dir}")
    vectors = []
    for start in range(0, len(chunks), 16):
        batch = chunks[start:start + 16]
        embedded = provider.embed([row["text"] for row in batch])
        if len(embedded) != len(batch):
            raise ValueError("Provider returned a different number of embeddings than inputs")
        vectors.extend(normalize(vector) for vector in embedded)
    if len({len(v) for v in vectors}) != 1:
        raise ValueError("Embedding dimensions differ within this index")
    for row, vector in zip(chunks, vectors):
        row["vector"] = vector
    payload = {
        "version": 1,
        "embedding_id": provider.embedding_id,
        "chunk_size": size,
        "chunk_overlap": overlap,
        "max_pages_per_pdf": max_pages,
        "max_chunks": max_chunks,
        "max_chunks_per_source": max_chunks_per_source,
        "ocr": {"enabled": ocr_enabled, "min_chars": ocr_min_chars,
                "dpi": ocr_dpi, "language": ocr_language},
        "warnings": warnings,
        "chunks": chunks,
    }
    path = Path(index_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    temporary.replace(path)
    return payload


def load_index(index_path, provider=None):
    payload = json.loads(Path(index_path).read_text(encoding="utf-8"))
    if provider is not None and payload["embedding_id"] != provider.embedding_id:
        raise ValueError("Embedding configuration changed; rebuild the index")
    return payload
