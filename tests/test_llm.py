"""Tests for the mock LLM client (classification + extraction heuristics)."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from smartingest.config import Settings
from smartingest.llm import (
    GeminiClient,
    LLMError,
    MockLLMClient,
    _fields_from_payload,
    _safe_json_loads,
    get_llm_client,
)
from smartingest.models import DocumentType, ExtractedFields


def test_mock_classifies_invoice(sample_invoice):
    client = MockLLMClient()
    result = client.classify(sample_invoice, "text/plain")
    assert result.document_type == DocumentType.INVOICE
    assert result.confidence > 0.5


def test_mock_extracts_invoice_fields(sample_invoice):
    client = MockLLMClient()
    fields, confidence = client.extract(sample_invoice, "text/plain", DocumentType.INVOICE)
    assert fields.vendor_name == "Acme Corp"
    assert fields.invoice_number == "INV-1001"
    assert fields.total_amount == 140.0
    assert len(fields.line_items) == 2
    assert confidence >= 0.75


def test_mock_unknown_for_empty(tmp_path):
    path = tmp_path / "blank.txt"
    path.write_text("lorem ipsum dolor", encoding="utf-8")
    result = MockLLMClient().classify(str(path), "text/plain")
    assert result.document_type == DocumentType.UNKNOWN


def test_safe_json_loads_strips_code_fence():
    raw = '```json\n{"a": 1}\n```'
    assert _safe_json_loads(raw) == {"a": 1}


def test_safe_json_loads_handles_garbage():
    assert _safe_json_loads("not json at all") == {}


def test_unparseable_reply_is_not_logged(caplog):
    # The project logger may not propagate, so attach the capture handler directly.
    from smartingest.llm import logger

    logger.addHandler(caplog.handler)
    try:
        _safe_json_loads('{"email": "jane.doe@example.com"')
        _fields_from_payload({"education": [{"institution": {"x": "jane.doe@example.com"}}]})
    finally:
        logger.removeHandler(caplog.handler)
    assert caplog.records
    assert "jane.doe" not in caplog.text


def test_classify_prompt_shows_plain_json():
    from smartingest.llm import _CLASSIFY_PROMPT

    assert "{{" not in _CLASSIFY_PROMPT


def test_line_item_amount_follows_line_total():
    fields = ExtractedFields.model_validate({"line_items": [{"line_total": 100.0}]})
    assert fields.line_items[0].amount == 100.0


def test_null_in_nested_field_does_not_discard_siblings():
    """A null inside a nested list entry must not sink the whole extraction.

    Regression: extractors emit ``"institution": null`` for absent values; that
    once raised a validation error and discarded every good top-level field.
    """
    fields = ExtractedFields.model_validate(
        {
            "candidate_name": "Jane Doe",
            "email": "jane.doe@example.com",
            "education": [{"institution": None, "degree": "B.Sc."}],
        }
    )
    assert fields.candidate_name == "Jane Doe"
    assert fields.email == "jane.doe@example.com"
    assert fields.education[0].institution == ""
    assert fields.education[0].degree == "B.Sc."


class _FakeModels:
    """Stand-in for ``client.models`` that scripts per-model responses."""

    def __init__(self, behaviour):
        self.behaviour = behaviour
        self.calls: list[str] = []

    def generate_content(self, model, contents, config):
        self.calls.append(model)
        outcome = self.behaviour[model]
        if isinstance(outcome, Exception):
            raise outcome
        return type("R", (), {"text": outcome})()


def _client_with(behaviour, models):
    client = GeminiClient(api_key="test-key", models=models)
    # ``client.models`` is read-only on the real SDK Client, so swap the whole
    # client for a fake exposing just the ``.models`` attribute we use.
    client._client = type("FakeClient", (), {"models": _FakeModels(behaviour)})()
    return client


def test_model_chain_dedups_and_orders():
    s = Settings(gemini_model="primary", gemini_model_fallbacks="backup, primary ,x")
    assert s.gemini_model_chain == ["primary", "backup", "x"]


def test_default_model_chain(monkeypatch):
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    monkeypatch.delenv("GEMINI_MODEL_FALLBACKS", raising=False)
    s = Settings(_env_file=None)
    assert s.gemini_model_chain == [
        "gemini-3.5-flash-lite",
        "gemini-3.8-flash",
        "gemini-3.6-flash",
    ]


def _unavailable_errors():
    """Every failure that should move on to the next model."""
    import httpx
    from google.genai import errors

    return [
        errors.ClientError(404, {"error": {"status": "NOT_FOUND"}}),
        errors.ClientError(429, {"error": {"status": "RESOURCE_EXHAUSTED"}}),
        errors.ServerError(500, {"error": {"status": "INTERNAL"}}),
        errors.ServerError(503, {"error": {"status": "UNAVAILABLE"}}),
        errors.ServerError(504, {"error": {"status": "DEADLINE_EXCEEDED"}}),
        httpx.ReadTimeout("timed out"),
        httpx.ConnectTimeout("timed out"),
    ]


@pytest.mark.parametrize(
    "failure",
    _unavailable_errors(),
    ids=["404", "429", "500", "503", "504", "read-timeout", "connect-timeout"],
)
def test_gemini_fails_over_when_model_unavailable(tmp_path, failure):
    doc = tmp_path / "d.txt"
    doc.write_text("INVOICE", encoding="utf-8")
    client = _client_with(
        {"primary": failure, "backup": '{"document_type": "invoice", "confidence": 0.9}'},
        models=["primary", "backup"],
    )

    result = client.classify(str(doc), "text/plain")
    assert client._client.models.calls == ["primary", "backup"]
    assert result.document_type == DocumentType.INVOICE


def test_gemini_non_quota_error_does_not_fail_over(tmp_path):
    from google.genai import errors

    doc = tmp_path / "d.txt"
    doc.write_text("INVOICE", encoding="utf-8")
    bad_request = errors.ClientError(400, {"error": {"status": "INVALID_ARGUMENT"}})
    client = _client_with(
        {"primary": bad_request, "backup": '{"document_type": "invoice"}'},
        models=["primary", "backup"],
    )

    with pytest.raises(LLMError):
        client.classify(str(doc), "text/plain")
    assert client._client.models.calls == ["primary"]  # no failover on 400


def test_gemini_raises_when_all_models_exhausted(tmp_path):
    from google.genai import errors

    doc = tmp_path / "d.txt"
    doc.write_text("INVOICE", encoding="utf-8")
    quota = errors.ClientError(429, {"error": {"status": "RESOURCE_EXHAUSTED"}})
    client = _client_with({"a": quota, "b": quota}, models=["a", "b"])

    with pytest.raises(LLMError, match="exhausted"):
        client.classify(str(doc), "text/plain")
    assert client._client.models.calls == ["a", "b"]


def test_gemini_raises_when_every_model_times_out(tmp_path):
    import httpx

    doc = tmp_path / "d.txt"
    doc.write_text("INVOICE", encoding="utf-8")
    slow = httpx.ReadTimeout("timed out")
    client = _client_with({"a": slow, "b": slow}, models=["a", "b"])

    with pytest.raises(LLMError, match="exhausted.*timed out"):
        client.classify(str(doc), "text/plain")
    assert client._client.models.calls == ["a", "b"]


def test_configured_timeout_reaches_the_sdk_in_milliseconds(monkeypatch):
    from google import genai

    seen = {}
    monkeypatch.setattr(genai, "Client", lambda **kwargs: seen.update(kwargs))
    get_llm_client(
        Settings(
            _env_file=None,
            gemini_api_key="test-key",
            smartingest_mock_llm=False,
            gemini_timeout_seconds=45,
        )
    )
    assert seen["http_options"].timeout == 45_000


def test_brief_outage_is_retried_on_the_same_model(tmp_path, monkeypatch):
    """Goes through the real SDK, with only the network replaced."""
    import httpx
    from google import genai
    from google.genai import types

    calls = []

    def respond(request):
        calls.append(request.url.path)
        if len(calls) == 1:
            return httpx.Response(503, json={"error": {"code": 503, "status": "UNAVAILABLE"}})
        text = '{"document_type": "invoice", "confidence": 0.9}'
        return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": text}]}}]})

    real_client = genai.Client

    def offline_client(api_key, http_options):
        http_options.client_args = {"transport": httpx.MockTransport(respond)}
        http_options.retry_options.initial_delay = 0.01
        http_options.retry_options.jitter = 0.01
        assert isinstance(http_options, types.HttpOptions)
        return real_client(api_key=api_key, http_options=http_options)

    monkeypatch.setattr(genai, "Client", offline_client)
    doc = tmp_path / "d.txt"
    doc.write_text("INVOICE", encoding="utf-8")

    result = GeminiClient(api_key="test-key", models=["primary", "backup"]).classify(
        str(doc), "text/plain"
    )

    assert result.document_type == DocumentType.INVOICE
    assert len(calls) == 2
    assert all("primary" in path for path in calls)


def test_timeout_below_api_minimum_is_rejected():
    with pytest.raises(ValidationError):
        Settings(_env_file=None, gemini_timeout_seconds=5)


def test_fields_from_payload_salvages_malformed_field():
    """A genuinely malformed value drops only its own key, not the rest."""
    fields, confidence = _fields_from_payload(
        {
            "confidence": 0.9,
            "vendor_name": "Acme Corp",
            "line_items": "this is not a list",  # malformed -> dropped
        }
    )
    assert fields.vendor_name == "Acme Corp"
    assert fields.line_items == []
    assert confidence == 0.9


def _reply(text, finish_reason):
    from google.genai import types

    candidate = types.Candidate(finish_reason=finish_reason)
    return type("R", (), {"text": text, "candidates": [candidate]})()


def _transcribing_client(response):
    client = GeminiClient(api_key="test-key", models=["primary"])
    models = type("M", (), {"generate_content": lambda self, **kwargs: response})()
    client._client = type("FakeClient", (), {"models": models})()
    return client


def test_gemini_transcribe_returns_complete_text(tmp_path):
    from google.genai import types

    doc = tmp_path / "d.png"
    doc.write_bytes(b"png")
    client = _transcribing_client(_reply("Total: 5", types.FinishReason.STOP))

    assert client.transcribe(str(doc), "image/png") == "Total: 5"


def test_gemini_transcribe_rejects_cut_off_text(tmp_path):
    from google.genai import types

    doc = tmp_path / "d.png"
    doc.write_bytes(b"png")
    client = _transcribing_client(_reply("Total", types.FinishReason.MAX_TOKENS))

    with pytest.raises(LLMError, match="incomplete"):
        client.transcribe(str(doc), "image/png")
