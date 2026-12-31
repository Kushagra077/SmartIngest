"""Tests for the evaluation harness (dataset, metrics, runner)."""

from __future__ import annotations

import json
from pathlib import Path

import yaml

from smartingest.config import get_settings
from smartingest.eval import replay
from smartingest.eval.dataset import EvalExample, load_dataset
from smartingest.eval.langsmith_eval import (
    classification_evaluator,
    field_f1_evaluator,
    routing_evaluator,
)
from smartingest.eval.metrics import (
    decision_metrics,
    evaluate_all,
    field_extraction_metrics,
    field_match,
)
from smartingest.eval.runner import run_evaluation
from smartingest.models import (
    DocumentType,
    ExtractedFields,
    PipelineResult,
    RouteDecision,
)
from smartingest.rules import Rules, load_rules


def test_load_golden_dataset():
    examples = load_dataset("data/eval/golden.jsonl")
    assert len(examples) == 5
    names = {e.name for e in examples}
    assert "invoice_acme" in names
    assert all(isinstance(e, EvalExample) for e in examples)


def test_field_match_normalises():
    assert field_match("Acme Corp", "acme corp")
    assert field_match(200.0, 200)
    assert not field_match("Acme", "Globex")


def test_field_extraction_metrics_counts():
    example = EvalExample(
        name="t",
        file="x",
        mime_type="text/plain",
        expected_type="invoice",
        expected_fields={"vendor_name": "Acme Corp", "total_amount": 100.0},
    )
    result = PipelineResult(
        job_id="t",
        fields=ExtractedFields(vendor_name="Acme Corp", total_amount=999.0),
    )
    score = field_extraction_metrics(example, result)
    assert score.true_positive == 1
    assert score.false_negative == 1
    assert score.false_positive == 1  # 999.0 is wrong, not just missing


def test_missing_field_hurts_recall_not_precision():
    example = EvalExample(
        name="t", file="x", mime_type="text/plain",
        expected_type="invoice",
        expected_fields={"vendor_name": "Acme Corp", "total_amount": 100.0},
    )
    result = PipelineResult(job_id="t", fields=ExtractedFields(vendor_name="Acme Corp"))
    score = field_extraction_metrics(example, result)
    assert score.precision == 1.0
    assert score.recall == 0.5


def test_eval_gate_fails_when_a_document_errors(monkeypatch):
    from smartingest.eval import runner

    def failed(name, file, mime):
        return PipelineResult(job_id=name, error="classification_failed: outage")

    monkeypatch.setattr(runner, "run_pipeline", failed)
    zero = ["--min-classification", "0", "--min-routing", "0", "--min-field-f1", "0"]
    assert runner.main(["--mock", *zero]) == 1


def test_evaluate_all_aggregates():
    example = EvalExample(
        name="t", file="x", mime_type="text/plain",
        expected_type="invoice", expected_fields={"vendor_name": "Acme Corp"},
        expected_route="auto_approve",
    )
    result = PipelineResult(
        job_id="t",
        document_type=DocumentType.INVOICE,
        fields=ExtractedFields(vendor_name="Acme Corp"),
        route=RouteDecision.AUTO_APPROVE,
    )
    report = evaluate_all([(example, result)])
    d = report.as_dict()
    assert d["classification_accuracy"] == 1.0
    assert d["routing_accuracy"] == 1.0
    assert d["field_f1"] == 1.0


def test_langsmith_evaluators():
    outputs = {
        "document_type": "invoice",
        "route": "auto_approve",
        "fields": {"vendor_name": "Acme Corp"},
    }
    reference = {
        "expected_type": "invoice",
        "expected_route": "auto_approve",
        "expected_fields": {"vendor_name": "acme corp"},
    }
    assert classification_evaluator(outputs, reference)["score"] == 1.0
    assert routing_evaluator(outputs, reference)["score"] == 1.0
    assert field_f1_evaluator(outputs, reference)["score"] == 1.0


def test_run_evaluation_end_to_end(monkeypatch):
    monkeypatch.setenv("SMARTINGEST_MOCK_LLM", "true")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    from smartingest.config import get_settings

    get_settings.cache_clear()
    report = run_evaluation("data/eval/golden.jsonl")
    get_settings.cache_clear()

    # In mock mode the heuristics handle the curated set perfectly.
    assert report.classification_accuracy == 1.0
    assert report.routing_accuracy == 1.0


def _invoice_example(name, group, absent=()):
    return EvalExample(
        name=name, file="x", mime_type="text/plain", expected_type="invoice",
        expected_fields={"vendor_name": "Acme, Corp.", "total_amount": 100.0},
        absent_fields=list(absent), group=group,
    )


def test_report_breaks_accuracy_down_and_lists_mistakes():
    good = PipelineResult(
        job_id="a",
        document_type=DocumentType.INVOICE,
        fields=ExtractedFields(vendor_name="ACME Corp", total_amount=100.0),
    )
    bad = PipelineResult(
        job_id="b",
        document_type=DocumentType.INVOICE,
        fields=ExtractedFields(vendor_name="Acme Corp", total_amount=10.0, invoice_number="7"),
    )
    report = evaluate_all(
        [
            (_invoice_example("a", "clean"), good),
            (_invoice_example("b", "photo", absent=["invoice_number"]), bad),
        ]
    )
    d = report.as_dict()
    assert d["accuracy_by_field"] == {"vendor_name": "2/2 (100%)", "total_amount": "1/2 (50%)"}
    assert d["accuracy_by_group"] == {"clean": "2/2 (100%)", "photo": "1/2 (50%)"}
    assert report.per_example[1]["wrong_fields"] == {
        "total_amount": {"expected": 100.0, "got": 10.0},
        "invoice_number": {"expected": None, "got": "7"},  # not in the document
    }
    assert report.field_score.false_positive == 2


def test_failed_documents_are_reported_but_not_scored():
    ok = PipelineResult(
        job_id="a",
        document_type=DocumentType.INVOICE,
        fields=ExtractedFields(vendor_name="Acme Corp", total_amount=100.0),
    )
    down = PipelineResult(job_id="b", error="all models exhausted")
    report = evaluate_all(
        [(_invoice_example("a", "clean"), ok), (_invoice_example("b", "clean"), down)]
    )
    d = report.as_dict()
    assert (d["n"], d["errors"], d["classification_accuracy"], d["field_f1"]) == (2, 1, 1.0, 1.0)


def test_failed_document_gets_one_more_try(monkeypatch):
    from smartingest.eval import runner

    seen = []

    def flaky(name, file, mime):
        seen.append(name)
        error = "outage" if seen.count(name) == 1 and name == "invoice_acme" else None
        return PipelineResult(job_id=name, error=error)

    monkeypatch.setattr(runner, "run_pipeline", flaky)
    report = runner.run_evaluation(workers=3)
    assert report.errors == 0
    assert seen.count("invoice_acme") == 2
    assert len(seen) == 6


def test_replay_reproduces_the_saved_routes(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("SMARTINGEST_MOCK_LLM", "true")
    monkeypatch.setenv("SMARTINGEST_RULES_PATH", "config/rules.yaml")
    get_settings.cache_clear()
    rows = json.loads(json.dumps(run_evaluation("data/eval/golden.jsonl").per_example))
    settings = get_settings()
    rules = load_rules(settings.smartingest_rules_path)

    for row in rows:
        route, reason = replay.replay_route(row, rules, settings)
        assert (route.value, reason) == (row["predicted_route"], row["route_reason"])
        assert set(row["usage"]["step_seconds"]) == {"scan", "classify", "extract"}

    # Different rules give a different route, with no new extraction.
    approved = next(r for r in rows if r["predicted_route"] == "auto_approve")
    nobody_known = Rules({"thresholds": rules.thresholds})
    route, reason = replay.replay_route(approved, nobody_known, settings)
    assert route == RouteDecision.FLAG_FOR_REVIEW
    assert "not in the whitelist" in reason

    saved = tmp_path / "result.json"
    saved.write_text(json.dumps({"per_example": rows}), encoding="utf-8")
    assert replay.main([str(saved)]) == 0
    assert "0 changed route" in capsys.readouterr().out
    get_settings.cache_clear()


def test_eval_rules_differ_from_the_real_ones_only_in_known_vendors():
    real = yaml.safe_load(Path("config/rules.yaml").read_text(encoding="utf-8"))
    used = yaml.safe_load(Path("data/eval/rules.yaml").read_text(encoding="utf-8"))
    assert len(used.pop("vendor_whitelist")) > len(real.pop("vendor_whitelist"))
    assert used == real, "run scripts/fetch_public_invoices.py again"


def test_public_invoices_are_split_and_each_has_an_expected_route():
    dev = load_dataset("data/eval/public_invoices.jsonl")
    test = load_dataset("data/eval/public_invoices_test.jsonl")
    assert (len(dev), len(test)) == (60, 107)
    assert not {e.name for e in dev} & {e.name for e in test}
    for split in (dev, test):
        assert {e.expected_route for e in split} == {"auto_approve", "flag_for_review"}


def test_decision_metrics_separate_wrong_approvals_from_needless_reviews():
    def row(name, route, expected="auto_approve", wrong=(), error=None):
        return {
            "name": name,
            "predicted_route": route,
            "expected_route": expected,
            "wrong_fields": dict.fromkeys(wrong, {}),
            "error": error,
        }

    d = decision_metrics(
        [
            row("good", "auto_approve"),
            row("bad-total", "auto_approve", wrong=["total_amount"]),
            row("bad-date", "flag_for_review", wrong=["invoice_date"]),
            row("bad-number", "auto_approve", wrong=["invoice_number"]),
            row("unknown-vendor", "auto_approve", expected="flag_for_review"),
            row("stopped", "flag_for_review"),
            {"name": "down", "expected_route": "auto_approve", "error": "outage"},
        ]
    )
    assert d == {
        "straight_through": "4/7 (57%)",
        "wrong_approvals": ["bad-total"],
        "approved_against_labels": ["unknown-vendor"],
        "catch_rate": "1/2 (50%)",
        "needless_reviews": "1/2 (50%)",
    }


def test_replay_check_fails_on_a_new_wrong_approval(tmp_path):
    invoice = {
        "vendor_name": "Acme Corp",
        "invoice_number": "INV-1",
        "invoice_date": "2026-01-15",
        "total_amount": 100.0,
        "currency": "USD",
    }
    row = {
        "name": "bad",
        "error": None,
        "expected_route": "flag_for_review",
        "predicted_type": "invoice",
        "predicted_route": "flag_for_review",
        "classification_confidence": 0.99,
        "extraction_confidence": 0.99,
        "security_findings": [],
        "wrong_fields": {},
        "fields": invoice,
    }
    saved = tmp_path / "result.json"

    def check(decisions):
        record = {"rules": "config/rules.yaml", "decisions": decisions, "per_example": [row]}
        saved.write_text(json.dumps(record), encoding="utf-8")
        return replay.main([str(saved), "--check"])

    assert check({"wrong_approvals": [], "approved_against_labels": []}) == 1
    assert check({"wrong_approvals": [], "approved_against_labels": ["bad"]}) == 0
