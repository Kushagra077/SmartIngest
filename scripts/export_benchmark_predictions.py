"""Turn saved eval results into the benchmark authors' predictions format.

Their scorer then judges the run by their rules, not this project's:
https://github.com/DrewKraken/invoice-extraction-benchmark

"flagged" means what it means there: the figures on the document do not add up.
It does not mean the document was sent to a person for some other reason.

    uv run python scripts/export_benchmark_predictions.py RESULT.json [...] --out predictions.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from smartingest.agents.validator import validate_fields
from smartingest.models import DocumentType, ExtractedFields
from smartingest.rules import load_rules

# Fields that only the total-reconciliation and tax-rate checks warn about.
_FIGURES = {"grand_total", "tax_amount"}


def prediction(row: dict, rules) -> dict:
    fields = ExtractedFields.model_validate(row["fields"])
    doc_type = DocumentType(row["predicted_type"])
    issues = validate_fields(fields, doc_type, rules, row.get("document_facts"))
    return {
        "vendor_name": fields.vendor_name,
        "invoice_number": fields.invoice_number,
        "invoice_date": fields.invoice_date,
        "due_date": fields.due_date,
        "currency": fields.currency,
        "subtotal": fields.subtotal,
        "tax": fields.tax_amount,
        "total_amount": fields.total_amount,
        "document_type": "invoice" if doc_type == DocumentType.INVOICE else "other",
        "line_items": [
            {"description": item.description, "amount": item.effective_total}
            for item in fields.line_items
        ],
        "flagged": any(issue.field in _FIGURES for issue in issues),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("results", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    documents: dict[str, dict] = {}
    models = set()
    for path in args.results:
        record = json.loads(path.read_text(encoding="utf-8"))
        models.add(record["model"])
        rules = load_rules(record.get("rules") or "config/rules.yaml")
        # A failed document is left out: the scorer counts it as "no result".
        documents.update(
            (row["name"], prediction(row, rules))
            for row in record["per_example"]
            if not row["error"]
        )
    args.out.write_text(
        json.dumps(
            {"system": f"SmartIngest ({', '.join(sorted(models))})", "documents": documents},
            indent=1,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"{len(documents)} predictions in {args.out}")


if __name__ == "__main__":
    main()
