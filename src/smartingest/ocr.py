"""Read the text of a PDF or image on this machine, with PP-OCRv6 (RapidOCR).

The OCR models ship inside the ``rapidocr`` package, so nothing is downloaded
and no document leaves the machine. Needs the ``local`` extra:
``uv sync --extra local``.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from threading import Lock

from smartingest.llm import LLMError

_lock = Lock()  # one page at a time: OCR already uses every core


@lru_cache(maxsize=1)
def _engine():
    try:
        from rapidocr import RapidOCR
    except ImportError as exc:
        raise LLMError("Reading scans locally needs RapidOCR: `uv sync --extra local`.") from exc
    return RapidOCR()


def lines_from_boxes(boxes, texts) -> str:
    """Rebuild lines: boxes at about the same height, read left to right."""
    placed = []
    for box, text in zip(boxes, texts, strict=True):
        ys, xs = [p[1] for p in box], [p[0] for p in box]
        placed.append(((min(ys) + max(ys)) / 2, max(ys) - min(ys), min(xs), text))
    lines: list[tuple[float, list]] = []
    for middle, height, left, text in sorted(placed):
        if lines and abs(middle - lines[-1][0]) < height * 0.6:
            lines[-1][1].append((left, text))
        else:
            lines.append((middle, [(left, text)]))
    return "\n".join("  ".join(text for _, text in sorted(words)) for _, words in lines)


def _read_page(image: bytes) -> str:
    result = _engine()(image)
    return "" if result.txts is None else lines_from_boxes(result.boxes, result.txts)


# One document is read by the scan, classify and extract steps in a row.
@lru_cache(maxsize=4)
def _read(file_path: str, mime_type: str, modified: int) -> str:
    from smartingest.local_llm import pdf_pages  # it imports from this module

    pages = pdf_pages(file_path) if mime_type == "application/pdf" else [Path(file_path).read_bytes()]
    return "\n".join(_read_page(page) for page in pages)


def read_text(file_path: str, mime_type: str) -> str:
    """Return the text on every page.

    Raises:
        LLMError: If the file can't be read or OCR is not installed.
    """
    try:
        with _lock:
            return _read(file_path, mime_type, os.stat(file_path).st_mtime_ns)
    except LLMError:
        raise
    except Exception as exc:  # a damaged file can fail anywhere in the image libraries
        raise LLMError(f"OCR failed on {Path(file_path).name}: {exc}") from exc
