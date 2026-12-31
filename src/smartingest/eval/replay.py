"""Replay routing on a saved eval result, without calling the model.

The business rules and the router run again, under the current settings and the
rules file the result was made with (or ``--rules``), on the fields and document facts saved in the result. Security
findings are taken as saved, because the scan of a PDF or image needs the model.

Usage:
    python -m smartingest.eval.replay data/eval/results/<file>.json [--rules <file>]

With ``--check`` it fails if the rules now approve something wrong that they did
not approve when the result was saved. CI runs this: it needs no model.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from smartingest.agents.router import route_decision
from smartingest.agents.validator import validate_fields
from smartingest.config import Settings, get_settings
from smartingest.eval.metrics import decision_metrics
from smartingest.logging_config import configure_logging
from smartingest.models import (
    DocumentType,
    ExtractedFields,
    RouteDecision,
    SecurityFinding,
)
from smartingest.rules import Rules, get_rules


def replay_route(
    row: dict[str, Any], rules: Rules, settings: Settings
) -> tuple[RouteDecision, str]:
    """Route one saved ``per_example`` row again."""
    doc_type = DocumentType(row["predicted_type"])
    fields = ExtractedFields.model_validate(row["fields"])
    return route_decision(
        {
            "document_type": doc_type,
            "classification_confidence": row["classification_confidence"],
            "extraction_confidence": row["extraction_confidence"],
            "fields": fields,
            "security_findings": [
                SecurityFinding.model_validate(f) for f in row["security_findings"]
            ],
            "validation_issues": validate_fields(
                fields, doc_type, rules, row.get("document_facts")
            ),
        },
        rules,
        settings,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Replay routing on a saved eval result.")
    parser.add_argument("result", type=Path)
    parser.add_argument("--rules", help="Rules file to try; default: the one the result used.")
    parser.add_argument("--check", action="store_true", help="Fail on a new wrong approval.")
    args = parser.parse_args(argv)

    configure_logging()
    settings = get_settings()
    record = json.loads(args.result.read_text(encoding="utf-8"))
    rules_path = args.rules or record.get("rules") or settings.smartingest_rules_path
    rules = get_rules(rules_path)
    rows = record["per_example"]
    scored = [row for row in rows if not row["error"]]
    if any("fields" not in row for row in scored):
        print(f"{args.result} was saved without the routing inputs. Run the eval again.")
        return 1

    routes: Counter[str] = Counter()
    changed = 0
    replayed = [row for row in rows if row["error"]]
    for row in scored:
        route, reason = replay_route(row, rules, settings)
        routes[route.value] += 1
        replayed.append({**row, "predicted_route": route.value})
        if route.value != row["predicted_route"]:
            changed += 1
            print(f"{row['name']}: {row['predicted_route']} -> {route.value}: {reason}")
    print(
        f"Replayed {len(scored)} document(s) with {rules_path}: "
        f"{dict(routes)}, {changed} changed route, {len(rows) - len(scored)} failed and left out."
    )
    decisions = None
    if any(row.get("expected_route") for row in scored):
        decisions = decision_metrics(replayed)
        print(json.dumps(decisions, indent=2))
    if args.check:
        return _check(decisions, record.get("decisions"))
    return 0


def _check(now: dict[str, Any] | None, saved: dict[str, Any] | None) -> int:
    """1 if a document is wrongly approved now that was not when saved."""
    if now is None or saved is None:
        print("Nothing to check against: the result holds no decisions.")
        return 1
    new = {
        name
        for key in ("wrong_approvals", "approved_against_labels")
        for name in set(now[key]) - set(saved[key])
    }
    if new:
        print(f"Newly approved wrongly: {', '.join(sorted(new))}")
        return 1
    print("No new wrong approval.")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
