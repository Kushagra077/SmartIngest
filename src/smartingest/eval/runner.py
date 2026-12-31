"""Local evaluation runner.

Runs every golden example through the real pipeline (in whatever LLM mode is
configured — mock by default) and prints an aggregate report. Exits non-zero
when metrics fall below thresholds, so it doubles as a CI regression gate.

Usage:
    python -m smartingest.eval.runner
    python -m smartingest.eval.runner --dataset data/eval/golden.jsonl --min-routing 0.9
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

from smartingest.config import get_settings
from smartingest.eval.dataset import DEFAULT_DATASET, EvalExample, load_dataset
from smartingest.eval.metrics import EvalReport, evaluate_all
from smartingest.graph import run_pipeline
from smartingest.logging_config import configure_logging, get_logger
from smartingest.models import PipelineResult

logger = get_logger(__name__)


def run_evaluation(
    dataset_path: str = DEFAULT_DATASET, workers: int = 1, limit: int | None = None
) -> EvalReport:
    """Execute the pipeline over the dataset and aggregate metrics.

    A document that failed (usually a provider outage) gets one more try at the end.
    """
    examples = load_dataset(dataset_path)[:limit]

    def run(ex: EvalExample) -> PipelineResult:
        return run_pipeline(ex.name, ex.file, ex.mime_type)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(run, examples))
    for i, result in enumerate(results):
        if result.error is not None:
            results[i] = run(examples[i])
    return evaluate_all(list(zip(examples, results, strict=True)))


def _print_report(report: EvalReport) -> None:
    print("\n=== SmartIngest evaluation ===")
    print(json.dumps(report.as_dict(), indent=2))
    print("\nPer-example:")
    for row in report.per_example:
        if row["error"]:
            print(f"  [failed] {row['name']}: {row['error'][:150]}")
            continue
        cls = "✓" if row["classification_ok"] else "✗"
        route = {True: "✓", False: "✗", None: "—"}[row["routing_ok"]]
        print(
            f"  [{cls} type | {route} route | F1 {row['field_f1']:.2f}] "
            f"{row['name']}: type={row['predicted_type']}, route={row['predicted_route']}"
            + "".join(
                f"\n      {name}: expected {w['expected']!r}, got {w['got']!r}"
                for name, w in row["wrong_fields"].items()
            )
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate the SmartIngest pipeline.")
    parser.add_argument("--dataset", default=DEFAULT_DATASET)
    parser.add_argument("--min-classification", type=float, default=0.8)
    parser.add_argument("--min-routing", type=float, default=0.8)
    parser.add_argument("--min-field-f1", type=float, default=0.7)
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Force offline mock-LLM mode (no API calls), overriding .env.",
    )
    parser.add_argument("--workers", type=int, default=1, help="Documents run at the same time.")
    parser.add_argument("--limit", type=int, help="Only run the first N documents.")
    parser.add_argument("--out", type=Path, help="Also write the full report as JSON.")
    args = parser.parse_args(argv)

    if args.mock:
        # An actual env var overrides any .env value in pydantic-settings;
        # clear the cache so the override is honoured.
        os.environ["SMARTINGEST_MOCK_LLM"] = "true"
        get_settings.cache_clear()

    configure_logging()
    report = run_evaluation(args.dataset, workers=args.workers, limit=args.limit)
    _print_report(report)
    if args.out:
        settings = get_settings()
        record = {
            "date": datetime.now(UTC).date().isoformat(),
            "dataset": args.dataset,
            "model": settings.model_name,
            "rules": settings.smartingest_rules_path,
            **report.as_dict(),
            "per_example": report.per_example,
        }
        args.out.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    failures = []
    if report.errors:
        failures.append(f"{report.errors} document(s) failed to process")
    if report.classification_accuracy < args.min_classification:
        failures.append(f"classification {report.classification_accuracy:.2f} < {args.min_classification}")
    if report.routing_total and report.routing_accuracy < args.min_routing:
        failures.append(f"routing {report.routing_accuracy:.2f} < {args.min_routing}")
    if report.field_score.f1 < args.min_field_f1:
        failures.append(f"field F1 {report.field_score.f1:.2f} < {args.min_field_f1}")

    if failures:
        print("\n❌ Eval gate FAILED: " + "; ".join(failures))
        return 1
    print("\n✅ Eval gate PASSED")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
