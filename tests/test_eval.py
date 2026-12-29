"""Tests for the evaluation harness (dataset, metrics, runner)."""

from __future__ import annotations

from smartingest.eval.dataset import EvalExample, load_dataset
from smartingest.eval.langsmith_eval import (
    classification_evaluator,
    field_f1_evaluator,
    routing_evaluator,
)
from smartingest.eval.metrics import (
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
