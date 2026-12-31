"""Model calls to a server on your own machine, so documents do not leave it.

Talks to the OpenAI-compatible API of llama.cpp's ``llama-server``. By default
OCR reads PDFs and images (see :mod:`smartingest.ocr`) and the model only sees
text, so a small one will do. With ``use_ocr=False`` the model gets the page
images and has to be one that reads them. There is no fallback: if the server is
down, the call fails. It never goes to Gemini instead.

Needs the ``local`` extra: ``uv sync --extra local``.
"""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path

import httpx

from smartingest.guardrails.source import read_text_source
from smartingest.llm import (
    _CLASSIFY_PROMPT,
    _EXTRACT_PROMPT,
    _TRANSCRIBE_PROMPT,
    LLMError,
    _classification_from_payload,
    _fields_from_payload,
    _safe_json_loads,
    _schema_for,
)
from smartingest.models import ClassificationResult, DocumentType, ExtractedFields
from smartingest.ocr import read_text
from smartingest.usage import record_tokens

_PDF_DPI = 150


def _data_url(data: bytes, mime_type: str) -> dict:
    url = f"data:{mime_type};base64,{base64.b64encode(data).decode()}"
    return {"type": "image_url", "image_url": {"url": url}}


def _text_part(text: str) -> list[dict]:
    return [{"type": "text", "text": f"<document>\n{text}\n</document>"}]


def _is_scan(mime_type: str) -> bool:
    return mime_type == "application/pdf" or mime_type.startswith("image/")


def pdf_pages(file_path: str) -> list[bytes]:
    """Every page as a PNG."""
    try:
        import pypdfium2
    except ImportError as exc:
        raise LLMError("Reading a PDF locally needs pypdfium2: `uv sync --extra local`.") from exc

    pages = []
    for page in pypdfium2.PdfDocument(file_path):
        buffer = io.BytesIO()
        page.render(scale=_PDF_DPI / 72).to_pil().save(buffer, "PNG")
        pages.append(buffer.getvalue())
    return pages


class LocalClient:
    """An :class:`~smartingest.llm.LLMClient` backed by a local model server."""

    def __init__(
        self,
        url: str,
        model: str,
        timeout_seconds: float,
        transport: httpx.BaseTransport | None = None,
        use_ocr: bool = True,
    ) -> None:
        self._model = model
        self._use_ocr = use_ocr
        # ``trust_env=False``: a proxy from the environment would send documents out.
        self._http = httpx.Client(
            base_url=url, timeout=timeout_seconds, transport=transport, trust_env=False
        )

    def _document_parts(self, file_path: str, mime_type: str) -> list[dict]:
        if self._use_ocr and _is_scan(mime_type):
            if text := read_text(file_path, mime_type):
                return _text_part(text)
            raise LLMError("OCR found no text on the document.")
        if mime_type == "application/pdf":
            return [_data_url(page, "image/png") for page in pdf_pages(file_path)]
        if mime_type.startswith("image/"):
            try:
                return [_data_url(Path(file_path).read_bytes(), mime_type)]
            except OSError as exc:
                raise LLMError(f"Failed to read file {file_path}: {exc}") from exc
        if text := read_text_source(file_path):
            return _text_part(text)
        raise LLMError(f"Cannot read {mime_type} locally.")

    def _generate(self, prompt: str, file_path: str, mime_type: str, *, as_json: bool) -> str:
        body = {
            "model": self._model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        *self._document_parts(file_path, mime_type),
                    ],
                }
            ],
            "temperature": 0,
            "max_tokens": 4096,
        }
        if as_json:
            body["response_format"] = {"type": "json_object"}
        try:
            response = self._http.post("/v1/chat/completions", json=body)
            response.raise_for_status()
            reply = response.json()
            choice = reply["choices"][0]
            text = choice["message"]["content"] or ""
        except (httpx.HTTPError, ValueError, KeyError, IndexError) as exc:
            raise LLMError(f"Local model request failed: {exc}") from exc
        used = reply.get("usage", {})
        record_tokens(
            self._model,
            used.get("prompt_tokens", 0),
            used.get("completion_tokens", 0),
            price=(0.0, 0.0),
        )
        # A cut-off reply would leave text unchecked or fields missing.
        if choice.get("finish_reason") != "stop":
            raise LLMError("The local model's reply is incomplete.")
        return text

    def transcribe(self, file_path: str, mime_type: str) -> str:
        if self._use_ocr and _is_scan(mime_type):
            return read_text(file_path, mime_type)
        return self._generate(_TRANSCRIBE_PROMPT, file_path, mime_type, as_json=False)

    def classify(self, file_path: str, mime_type: str) -> ClassificationResult:
        text = self._generate(_CLASSIFY_PROMPT, file_path, mime_type, as_json=True)
        return _classification_from_payload(_safe_json_loads(text))

    def extract(
        self, file_path: str, mime_type: str, document_type: DocumentType
    ) -> tuple[ExtractedFields, float]:
        prompt = _EXTRACT_PROMPT.format(
            doc_type=document_type.value,
            schema=json.dumps(_schema_for(document_type), indent=2),
        )
        text = self._generate(prompt, file_path, mime_type, as_json=True)
        return _fields_from_payload(_safe_json_loads(text))
