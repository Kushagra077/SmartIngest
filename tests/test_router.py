"""Tests for the deterministic Router decision logic."""

from __future__ import annotations

import pytest

from smartingest.agents.router import route_decision
from smartingest.config import Settings
from smartingest.models import (
    DocumentType,
    ExtractedFields,
    RouteDecision,
    SecurityCategory,
    SecurityFinding,
    ValidationIssue,
)


def test_auto_approve_clean_invoice(rules, settings):
    state = {
        "document_type": DocumentType.INVOICE,
        "classification_confidence": 0.95,
        "fields": ExtractedFields(vendor_name="Acme Corp", total_amount=100.0, currency="USD"),
        "validation_issues": [],
    }
    decision, _ = route_decision(state, rules, settings)
    assert decision == RouteDecision.AUTO_APPROVE


def test_reject_on_error_issue(rules, settings):
    state = {
        "document_type": DocumentType.INVOICE,
        "classification_confidence": 0.95,
        "fields": ExtractedFields(),
        "validation_issues": [ValidationIssue(field="total_amount", message="bad")],
    }
    decision, reason = route_decision(state, rules, settings)
    assert decision == RouteDecision.REJECT
    assert "total_amount" in reason


def test_flag_on_warning(rules, settings):
    state = {
        "document_type": DocumentType.INVOICE,
        "classification_confidence": 0.95,
        "fields": ExtractedFields(vendor_name="Acme Corp", total_amount=100.0),
        "validation_issues": [
            ValidationIssue(field="vendor_name", message="unknown", severity="warning")
        ],
    }
    decision, _ = route_decision(state, rules, settings)
    assert decision == RouteDecision.FLAG_FOR_REVIEW


def test_flag_on_large_invoice(rules, settings):
    state = {
        "document_type": DocumentType.INVOICE,
        "classification_confidence": 0.95,
        "fields": ExtractedFields(vendor_name="Acme Corp", total_amount=50000.0),
        "validation_issues": [],
    }
    decision, reason = route_decision(state, rules, settings)
    assert decision == RouteDecision.FLAG_FOR_REVIEW
    assert "cap" in reason


@pytest.mark.parametrize(
    "total,currency,expected,reason_part",
    [
        (50_000.0, "ZAR", RouteDecision.AUTO_APPROVE, "passed"),
        (50_000.0, "usd", RouteDecision.FLAG_FOR_REVIEW, "exceeds"),
        (10.0, "JPY", RouteDecision.FLAG_FOR_REVIEW, "No auto-approve cap for currency JPY"),
        (10.0, None, RouteDecision.FLAG_FOR_REVIEW, "No auto-approve cap for currency unknown"),
    ],
)
def test_each_currency_has_its_own_cap(rules, settings, total, currency, expected, reason_part):
    state = {
        "document_type": DocumentType.INVOICE,
        "fields": ExtractedFields(vendor_name="Acme Corp", total_amount=total, currency=currency),
        "validation_issues": [],
    }
    decision, reason = route_decision(state, rules, settings)
    assert decision == expected
    assert reason_part in reason


def test_reject_unknown_type(rules, settings):
    state = {
        "document_type": DocumentType.UNKNOWN,
        "validation_issues": [],
        "fields": ExtractedFields(),
    }
    decision, _ = route_decision(state, rules, settings)
    assert decision == RouteDecision.REJECT


@pytest.mark.parametrize(
    "issues,expected",
    [
        ([], RouteDecision.FLAG_FOR_REVIEW),
        ([ValidationIssue(field="total_amount", message="bad")], RouteDecision.REJECT),
    ],
)
def test_suspected_injection_is_never_approved(rules, settings, issues, expected):
    state = {
        "document_type": DocumentType.INVOICE,
        "classification_confidence": 0.95,
        "fields": ExtractedFields(vendor_name="Acme Corp", total_amount=100.0, currency="USD"),
        "validation_issues": issues,
        "security_findings": [
            SecurityFinding(
                category=SecurityCategory.INJECTION,
                message="Possible prompt injection (instruction override).",
                severity="error",
            )
        ],
    }
    decision, _ = route_decision(state, rules, settings)
    assert decision == expected


@pytest.mark.parametrize(
    "backend,choice,expected",
    [
        ("local", None, RouteDecision.FLAG_FOR_REVIEW),
        ("local", True, RouteDecision.AUTO_APPROVE),
        ("gemini", None, RouteDecision.AUTO_APPROVE),
        ("gemini", False, RouteDecision.FLAG_FOR_REVIEW),
    ],
)
def test_a_local_model_does_not_approve_unless_told_to(rules, backend, choice, expected):
    settings = Settings(
        _env_file=None,
        smartingest_mock_llm=False,
        gemini_api_key="k",
        smartingest_llm_backend=backend,
        smartingest_auto_approve=choice,
    )
    state = {
        "document_type": DocumentType.INVOICE,
        "classification_confidence": 0.95,
        "fields": ExtractedFields(vendor_name="Acme Corp", total_amount=100.0, currency="USD"),
        "validation_issues": [],
    }
    assert route_decision(state, rules, settings)[0] == expected
