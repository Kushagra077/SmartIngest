"""Tests for the local model client, against a stand-in server."""

from __future__ import annotations

import json

import httpx
import pytest

from smartingest.config import Settings
from smartingest.llm import LLMError, get_llm_client
from smartingest.local_llm import LocalClient
from smartingest.models import DocumentType
from smartingest.ocr import lines_from_boxes
from smartingest.usage import track_usage


def _client(handler, use_ocr=False):
    transport = httpx.MockTransport(handler)
    return LocalClient("http://127.0.0.1:8080", "m", 10, transport=transport, use_ocr=use_ocr)


def _reply(content, finish="stop"):
    return httpx.Response(
        200,
        json={
            "choices": [{"message": {"content": content}, "finish_reason": finish}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 20},
        },
    )


def test_reads_an_image_and_counts_it_as_free(tmp_path):
    image = tmp_path / "scan.png"
    image.write_bytes(b"\x89PNG fake")
    seen = []

    def server(request):
        seen.append(json.loads(request.content))
        return _reply('{"vendor_name": "Acme Corp", "confidence": 0.9}')

    with track_usage() as usage:
        fields, confidence = _client(server).extract(str(image), "image/png", DocumentType.INVOICE)

    assert (fields.vendor_name, confidence) == ("Acme Corp", 0.9)
    assert seen[0]["messages"][0]["content"][1]["image_url"]["url"].startswith("data:image/png")
    assert (usage.calls, usage.input_tokens, usage.cost_usd) == (1, 100, 0.0)


@pytest.mark.parametrize(
    "handler",
    [
        lambda request: httpx.Response(500),
        lambda request: _reply("half a transcr", finish="length"),
    ],
    ids=["server-error", "cut-off"],
)
def test_a_failed_reply_is_an_error(tmp_path, handler):
    document = tmp_path / "a.txt"
    document.write_text("INVOICE", encoding="utf-8")
    with pytest.raises(LLMError):
        _client(handler).transcribe(str(document), "text/plain")


def test_local_backend_needs_no_key_and_is_never_gemini():
    settings = Settings(
        _env_file=None,
        smartingest_llm_backend="local",
        smartingest_mock_llm=False,
        gemini_api_key=None,
    )
    assert not settings.use_mock_llm
    assert isinstance(get_llm_client(settings), LocalClient)
    assert settings.model_name == "qwen3.5-2b"


def test_with_ocr_the_model_only_gets_text(tmp_path, monkeypatch):
    image = tmp_path / "scan.png"
    image.write_bytes(b"\x89PNG fake")
    monkeypatch.setattr("smartingest.local_llm.read_text", lambda path, mime: "INVOICE 7")
    seen = []

    def server(request):
        seen.append(json.loads(request.content))
        return _reply('{"document_type": "invoice", "confidence": 0.9}')

    client = _client(server, use_ocr=True)
    assert client.transcribe(str(image), "image/png") == "INVOICE 7"
    assert seen == []  # the transcript needs no model
    client.classify(str(image), "image/png")
    parts = seen[0]["messages"][0]["content"]
    assert [part["type"] for part in parts] == ["text", "text"]
    assert "INVOICE 7" in parts[1]["text"]


def test_a_page_without_text_is_an_error(tmp_path, monkeypatch):
    monkeypatch.setattr("smartingest.local_llm.read_text", lambda path, mime: "")
    with pytest.raises(LLMError):
        _client(lambda request: _reply("{}"), use_ocr=True).classify("blank.png", "image/png")


def test_boxes_become_lines_read_left_to_right():
    def box(x, y):
        return [[x, y], [x + 50, y], [x + 50, y + 10], [x, y + 10]]

    boxes = [box(200, 2), box(0, 0), box(0, 40)]
    assert lines_from_boxes(boxes, ["10.00", "Widget", "TOTAL"]) == "Widget  10.00\nTOTAL"
