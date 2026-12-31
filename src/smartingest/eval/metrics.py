"""Evaluation metrics for the document pipeline.

Metrics intentionally mirror what a client cares about:

* **classification accuracy** — right document type?
* **field-level precision/recall/F1** — are extracted fields correct?
* **routing accuracy** — right action (approve/flag/reject)?
* **errors** — how many documents failed to process at all?

All metrics operate on plain Python structures so they're trivially testable
and reusable as LangSmith evaluators.
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field
from statistics import median, quantiles
from typing import Any

from smartingest.eval.dataset import EvalExample
from smartingest.models import PipelineResult, Usage


def _norm(value: Any) -> str:
    """Normalise a value for comparison: case, spacing, punctuation, number format."""
    if value is None:
        return ""
    if isinstance(value, (int, float)):
        return f"{float(value):.2f}"
    return " ".join(re.sub(r"[^\w]+", " ", str(value).lower()).split())


def field_match(expected: Any, actual: Any) -> bool:
    """Whether an expected field value matches the extracted one."""
    return _norm(expected) == _norm(actual)


@dataclass
class FieldScore:
    """Precision/recall/F1 for field extraction over the dataset."""

    true_positive: int = 0
    false_positive: int = 0
    false_negative: int = 0

    @property
    def precision(self) -> float:
        denom = self.true_positive + self.false_positive
        return self.true_positive / denom if denom else 0.0

    @property
    def recall(self) -> float:
        denom = self.true_positive + self.false_negative
        return self.true_positive / denom if denom else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if (p + r) else 0.0


@dataclass
class EvalReport:
    """Aggregate evaluation results across the dataset."""

    n: int = 0
    classification_correct: int = 0
    routing_correct: int = 0
    routing_total: int = 0
    errors: int = 0
    by_field: dict[str, list[int]] = field(default_factory=lambda: defaultdict(lambda: [0, 0]))
    by_group: dict[str, list[int]] = field(default_factory=lambda: defaultdict(lambda: [0, 0]))
    usages: list[Usage] = field(default_factory=list)
    field_score: FieldScore = field(default_factory=FieldScore)
    per_example: list[dict[str, Any]] = field(default_factory=list)

    @property
    def classification_accuracy(self) -> float:
        scored = self.n - self.errors
        return self.classification_correct / scored if scored else 0.0

    @property
    def routing_accuracy(self) -> float:
        return self.routing_correct / self.routing_total if self.routing_total else 0.0

    def as_dict(self) -> dict[str, Any]:
        return {
            "n": self.n,
            "errors": self.errors,
            "classification_accuracy": round(self.classification_accuracy, 3),
            "routing_accuracy": round(self.routing_accuracy, 3) if self.routing_total else None,
            "field_precision": round(self.field_score.precision, 3),
            "field_recall": round(self.field_score.recall, 3),
            "field_f1": round(self.field_score.f1, 3),
            "decisions": decision_metrics(self.per_example) if self.routing_total else None,
            "usage": self.usage_summary(),
            "accuracy_by_field": _ratios(self.by_field),
            "accuracy_by_group": _ratios(self.by_group),
        }

    def usage_summary(self) -> dict[str, Any]:
        """Cost and latency per document, over the documents that called a model."""
        used = [u for u in self.usages if u.calls]
        if not used:
            return {}
        costs = [u.cost_usd for u in used if u.cost_usd is not None]
        seconds = [u.seconds for u in used]
        models: dict[str, int] = defaultdict(int)
        for usage in used:
            for model, calls in usage.models.items():
                models[model] += calls
        return {
            "mean_cost_usd": round(sum(costs) / len(costs), 5) if costs else None,
            "mean_tokens_in": round(sum(u.input_tokens for u in used) / len(used)),
            "mean_tokens_out": round(sum(u.output_tokens for u in used) / len(used)),
            "p50_seconds": round(median(seconds), 1),
            "p95_seconds": round(quantiles(seconds, n=20, method="inclusive")[-1], 1)
            if len(seconds) > 1
            else seconds[0],
            "calls_by_model": dict(models),
        }


# A mistake in one of these is money paid wrongly if the invoice is approved.
_PAYMENT_FIELDS = frozenset(
    {"vendor_name", "invoice_date", "due_date", "currency", "subtotal", "tax_amount", "total_amount"}
)


def _share(part: int, whole: int) -> str | None:
    return f"{part}/{whole} ({part / whole:.0%})" if whole else None


def decision_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """How safe the approve decisions were, from ``per_example`` rows.

    A *wrong* invoice has a mistake in an amount, currency, vendor or date. A
    failed document counts as sent to a person.
    """
    read = [r for r in rows if not r["error"]]
    approved = [r for r in read if r["predicted_route"] == "auto_approve"]
    wrong = [r for r in read if _PAYMENT_FIELDS & r["wrong_fields"].keys()]
    wrong_approved = [r["name"] for r in wrong if r in approved]
    approvable = [
        r for r in read if r["expected_route"] == "auto_approve" and not r["wrong_fields"]
    ]
    return {
        "straight_through": _share(len(approved), len(rows)),
        "wrong_approvals": wrong_approved,
        # Approved although the labels call for a person, whatever was read.
        "approved_against_labels": [
            r["name"] for r in approved if r["expected_route"] != "auto_approve"
        ],
        "catch_rate": _share(len(wrong) - len(wrong_approved), len(wrong)),
        "needless_reviews": _share(sum(r not in approved for r in approvable), len(approvable)),
    }


def _ratios(counts: dict[str, list[int]]) -> dict[str, str]:
    return {k: f"{ok}/{n} ({ok / n:.0%})" for k, (ok, n) in counts.items()}


def classification_accuracy(example: EvalExample, result: PipelineResult) -> bool:
    """Single-example classification correctness."""
    return result.document_type.value == example.expected_type


def routing_accuracy(example: EvalExample, result: PipelineResult) -> bool | None:
    """Single-example routing correctness (None if no label)."""
    if example.expected_route is None:
        return None
    return (result.route.value if result.route else None) == example.expected_route


def field_extraction_metrics(example: EvalExample, result: PipelineResult) -> FieldScore:
    """Per-example field precision/recall accounting.

    For each *expected* field: a correct value is a true positive, a missing
    value is a false negative, and a wrong value is both a false positive and a
    false negative. Extra extracted fields aren't penalised, since the dataset
    only labels a high-value subset.
    """
    score = FieldScore()
    actual = result.fields.model_dump()
    for name, expected_value in example.expected_fields.items():
        value = actual.get(name)
        if field_match(expected_value, value):
            score.true_positive += 1
            continue
        score.false_negative += 1
        if value not in (None, "", []):
            score.false_positive += 1
    for name in example.absent_fields:
        if actual.get(name) not in (None, "", []):
            score.false_positive += 1  # invented: the document doesn't show it
    return score


def evaluate_all(
    pairs: list[tuple[EvalExample, PipelineResult]],
) -> EvalReport:
    """Aggregate metrics across all (example, result) pairs."""
    report = EvalReport()
    for example, result in pairs:
        report.n += 1
        report.usages.append(result.usage)
        if result.error is not None:
            # An outage is not a reading mistake: report it, don't score it.
            report.errors += 1
            report.per_example.append(
                {
                    "name": example.name,
                    "expected_route": example.expected_route,
                    "error": result.error,
                }
            )
            continue

        cls_ok = classification_accuracy(example, result)
        report.classification_correct += int(cls_ok)

        route_ok = routing_accuracy(example, result)
        if route_ok is not None:
            report.routing_total += 1
            report.routing_correct += int(route_ok)

        fs = field_extraction_metrics(example, result)
        report.field_score.true_positive += fs.true_positive
        report.field_score.false_positive += fs.false_positive
        report.field_score.false_negative += fs.false_negative

        actual = result.fields.model_dump()
        wrong = {}
        for name, expected in example.expected_fields.items():
            ok = field_match(expected, actual.get(name))
            for key, counts in ((name, report.by_field), (example.group, report.by_group)):
                if key:
                    counts[key][0] += int(ok)
                    counts[key][1] += 1
            if not ok:
                wrong[name] = {"expected": expected, "got": actual.get(name)}
        for name in example.absent_fields:
            if actual.get(name) not in (None, "", []):
                wrong[name] = {"expected": None, "got": actual[name]}

        report.per_example.append(
            {
                "name": example.name,
                "classification_ok": cls_ok,
                "routing_ok": route_ok,
                "expected_route": example.expected_route,
                "field_f1": round(fs.f1, 3),
                "predicted_type": result.document_type.value,
                "predicted_route": result.route.value if result.route else None,
                "error": None,
                "wrong_fields": wrong,
                "retries": result.retries,
                "extraction_confidence": result.extraction_confidence,
                # With the two above, everything routing reads (see eval/replay.py).
                "route_reason": result.route_reason,
                "classification_confidence": result.classification_confidence,
                "security_findings": [f.model_dump(mode="json") for f in result.security_findings],
                "fields": result.fields.model_dump(mode="json"),
                "document_facts": result.document_facts,
                "usage": result.usage.model_dump(mode="json"),
            }
        )
    return report
