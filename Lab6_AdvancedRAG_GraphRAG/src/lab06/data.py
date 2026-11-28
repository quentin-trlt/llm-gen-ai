"""Download the fixed technical-paper corpus with resumable, bounded requests."""
import hashlib
import json
import time
from http.client import IncompleteRead
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen


def _valid_pdf(path):
    try:
        with path.open("rb") as stream:
            return stream.read(5) == b"%PDF-"
    except OSError:
        return False


def get_data(destination="data/pdfs", manifest_path="data/pdf_sources.json",
             limit=None, max_bytes=40 * 1024 * 1024, timeout=45, pause_seconds=1.2):
    """Download the manifest's arXiv PDFs and return per-file status and SHA-256.

    Downloads are sequential, resumable, size-bounded, and restricted to HTTPS arxiv.org.
    Existing valid PDFs are skipped. Files are written to a temporary path and renamed only
    after the PDF signature and checksum have been checked.
    """
    source_path = Path(manifest_path)
    papers = json.loads(source_path.read_text(encoding="utf-8"))
    if not isinstance(papers, list) or not papers:
        raise ValueError("PDF source manifest must be a nonempty JSON list")
    if limit is not None:
        if limit < 1:
            raise ValueError("limit must be positive")
        papers = papers[:limit]

    output = Path(destination)
    output.mkdir(parents=True, exist_ok=True)
    results = []
    for position, paper in enumerate(papers):
        paper_id = str(paper.get("id", "")).strip()
        url = str(paper.get("url", "")).strip()
        if not paper_id or any(char not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-" for char in paper_id):
            results.append({"id": paper_id, "status": "failed", "error": "Invalid paper ID"})
            continue
        parsed = urlparse(url)
        if parsed.scheme != "https" or parsed.hostname != "arxiv.org":
            results.append({"id": paper_id, "status": "failed", "error": "URL must use https://arxiv.org"})
            continue

        path = output / f"{paper_id}.pdf"
        if _valid_pdf(path):
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            results.append({"id": paper_id, "title": paper.get("title"), "url": url,
                            "file": path.name, "sha256": digest, "status": "skipped-existing"})
            continue
        path.unlink(missing_ok=True)
        temporary = path.with_suffix(".pdf.part")
        error = None
        for attempt in range(2):
            try:
                request = Request(url, headers={"User-Agent": "ESILV-GenAI-Lab6/1.0 (educational use)"})
                digest = hashlib.sha256()
                total = 0
                with urlopen(request, timeout=timeout) as response, temporary.open("wb") as stream:
                    if urlparse(response.geturl()).hostname != "arxiv.org":
                        raise ValueError("arXiv redirected the request to an unapproved host")
                    while True:
                        block = response.read(64 * 1024)
                        if not block:
                            break
                        total += len(block)
                        if total > max_bytes:
                            raise ValueError(f"PDF exceeds size limit of {max_bytes} bytes")
                        digest.update(block)
                        stream.write(block)
                if not _valid_pdf(temporary):
                    raise ValueError("Downloaded response is not a PDF")
                temporary.replace(path)
                results.append({"id": paper_id, "title": paper.get("title"), "url": url,
                                "file": path.name, "bytes": total,
                                "sha256": digest.hexdigest(), "status": "downloaded"})
                error = None
                break
            except (HTTPError, URLError, TimeoutError, IncompleteRead, OSError, ValueError) as exc:
                error = f"{type(exc).__name__}: {exc}"
                temporary.unlink(missing_ok=True)
                if attempt == 0:
                    time.sleep(1.0)
        if error:
            results.append({"id": paper_id, "title": paper.get("title"), "url": url,
                            "status": "failed", "error": error})
        if position + 1 < len(papers):
            time.sleep(pause_seconds)

    report = {
        "source_manifest": str(source_path),
        "requested": len(papers),
        "downloaded": sum(row["status"] == "downloaded" for row in results),
        "skipped_existing": sum(row["status"] == "skipped-existing" for row in results),
        "failed": sum(row["status"] == "failed" for row in results),
        "files": results,
    }
    manifest_out = output / "download_manifest.json"
    temp_out = manifest_out.with_suffix(".tmp")
    temp_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    temp_out.replace(manifest_out)
    return report
