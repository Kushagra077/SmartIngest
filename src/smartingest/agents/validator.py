"""Validator agent — applies deterministic business rules to extracted fields.

Unlike the other agents this node makes **no LLM call**. It runs cheap,
auditable, deterministic checks (required fields, totals, dates, vendor
whitelist) sourced from ``config/rules.yaml``. Determinism here is a feature:
routing decisions must be reproducible and explainable.
"""

from __future__ import annotations

import re
from datetime import date
from typing import Any

from smartingest.config import Settings, get_settings
from smartingest.guardrails import (
    check_grounding,
    detect_sensitive_fields,
    read_text_source,
)
from smartingest.logging_config import get_logger
from smartingest.models import DocumentType, ExtractedFields, ValidationIssue
from smartingest.rules import Rules, get_rules
from smartingest.state import AgentState

logger = get_logger(__name__)


def _parse_iso(value: str | None) -> date | None:
    """Parse a ``YYYY-MM-DD`` string to a date, or None if absent/invalid."""
    if not value:
        return None
    try:
        return date.fromisoformat(value)
    except (ValueError, TypeError):
        return None


def _is_empty(value: object) -> bool:
    """Whether a field value counts as missing.

    Treats ``None``, blank strings and empty collections as missing, but *not*
    a numeric ``0`` / ``0.0`` or boolean ``False`` — those are legitimate
    extracted values (e.g. an invoice total of ``0.00``) and must not be
    reported as absent. (Plain ``in (None, "", [], 0)`` would, since
    ``0 == 0.0 == False``.)
    """
    if value is None:
        return True
    if isinstance(value, str):
        return not value.strip()
    if isinstance(value, (list, dict, set, tuple)):
        return len(value) == 0
    return False


def _check_required_fields(
    fields: ExtractedFields, required: list[str], severity: str = "error"
) -> list[ValidationIssue]:
    """Flag any required field that is missing or empty."""
    issues: list[ValidationIssue] = []
    for name in required:
        if _is_empty(getattr(fields, name, None)):
            issues.append(
                ValidationIssue(
                    field=name,
                    message=f"Required field '{name}' is missing.",
                    severity=severity,
                )
            )
    return issues


def _check_subtotal(fields: ExtractedFields, tolerance: float) -> list[ValidationIssue]:
    """Check that the subtotal fits both the total below it and the lines above it.

    The total check accepts any one sum that works, so a wrong subtotal can hide
    behind lines that match, and wrong lines behind a subtotal that does.
    """
    subtotal, total = fields.subtotal, fields.effective_total
    if subtotal is None or total is None:
        return []
    tax, shipping = fields.tax_amount or 0.0, fields.shipping or 0.0
    discount = abs(fields.discount or 0.0)

    def matches(value: float, options: list[float]) -> bool:
        return any(round(abs(value - option), 2) <= tolerance for option in options)

    issues: list[ValidationIssue] = []
    # The discount may already be taken off the subtotal.
    after = subtotal + tax + shipping
    if not matches(total, [after, after - discount]):
        issues.append(
            _warning("subtotal", f"Subtotal {subtotal} plus tax {tax} does not give the total {total}.")
        )
    if fields.line_items:
        lines = sum(item.effective_total for item in fields.line_items)
        # Line amounts may include tax, and shipping may be one of the lines.
        bases = [subtotal, subtotal + tax, subtotal + shipping, subtotal + tax + shipping]
        if not matches(lines, bases + [base + discount for base in bases]):
            issues.append(
                _warning("subtotal", f"Line items add up to {lines:.2f}, not the subtotal {subtotal}.")
            )
    return issues


def _check_invoice(fields: ExtractedFields, rules: Rules) -> list[ValidationIssue]:
    """Invoice checks: total reconciliation, due-date order, tax-id, whitelist."""
    issues: list[ValidationIssue] = []
    total = fields.effective_total

    # Reconcile the grand total. Invoices vary in whether line totals and the
    # stated subtotal are tax-inclusive or tax-exclusive, so we accept the total
    # if *any* common interpretation reconciles within tolerance:
    #   (a) subtotal + tax + shipping - discount        (canonical pre-tax base)
    #   (b) sum(line_totals) + tax + shipping - discount (line totals excl. tax)
    #   (c) sum(line_totals) + shipping - discount       (line totals incl. tax)
    if total is not None and (fields.line_items or fields.subtotal is not None):
        line_sum = round(sum(item.effective_total for item in fields.line_items), 2)
        tax = fields.tax_amount or 0.0
        shipping = fields.shipping or 0.0
        discount = fields.discount or 0.0
        tolerance = rules.doc_type_rules("invoice").get("total_tolerance", 0.01)

        candidates: list[float] = []
        if fields.subtotal is not None:
            candidates.append(round(fields.subtotal + tax + shipping - discount, 2))
        if fields.line_items:
            candidates.append(round(line_sum + tax + shipping - discount, 2))
            candidates.append(round(line_sum + shipping - discount, 2))

        if candidates and not any(abs(c - total) <= tolerance for c in candidates):
            issues.append(
                ValidationIssue(
                    field="grand_total",
                    message=(
                        f"Grand total {total} does not reconcile with components "
                        f"(candidates {sorted(set(candidates))}, tolerance {tolerance})."
                    ),
                    severity="warning",  # a person can see which number is wrong
                )
            )

    if not issues:  # the total adds up one way, so check the subtotal's own sums
        issues += _check_subtotal(fields, rules.doc_type_rules("invoice").get("total_tolerance", 0.01))

    # A tax is stated but not the amount before tax. Without a tax, lines that add
    # up to the total need no subtotal.
    if fields.line_items and total is not None and fields.subtotal is None and fields.tax_amount:
        issues.append(_warning("subtotal", "Tax is charged but no subtotal was read."))

    if total is not None and total < 0:
        issues.append(_warning("total_amount", f"Total {total} is negative, as on a credit note."))

    # A large discount is an easy way to shrink or disguise what is owed.
    max_share = rules.doc_type_rules("invoice").get("max_discount_share")
    if max_share is not None and fields.discount:
        discount = abs(fields.discount)
        before = fields.subtotal or sum(item.effective_total for item in fields.line_items)
        before = before or (total or 0.0) + discount
        if discount > before * max_share:
            issues.append(
                _warning("discount", f"Discount {discount} is more than {max_share:.0%} of {before}.")
            )

    # due_date must not precede invoice_date.
    invoice_d = _parse_iso(fields.invoice_date)
    due_d = _parse_iso(fields.due_date)
    if invoice_d and due_d and due_d < invoice_d:
        issues.append(
            ValidationIssue(
                field="due_date",
                message=f"due_date {fields.due_date} precedes invoice_date {fields.invoice_date}.",
            )
        )

    # Vendor tax id should be well-formed against one of the known schemes.
    if fields.vendor_tax_id:
        patterns = rules.tax_id_formats.values()
        normalized = fields.vendor_tax_id.replace(" ", "").upper()
        if patterns and not any(re.match(p, normalized) for p in patterns):
            issues.append(
                ValidationIssue(
                    field="vendor_tax_id",
                    message=f"Tax id '{fields.vendor_tax_id}' does not match a known GSTIN/PAN/VAT/EIN format.",
                    severity="warning",
                )
            )

    # Vendor whitelist is a soft check (warning, not a hard error). A missing
    # vendor is already an error via required-fields, so only warn when present.
    if fields.vendor_name and not rules.is_vendor_whitelisted(fields.vendor_name):
        issues.append(
            ValidationIssue(
                field="vendor_name",
                message=f"Vendor '{fields.vendor_name}' is not in the whitelist.",
                severity="warning",
            )
        )
    return issues


def _check_contract(fields: ExtractedFields) -> list[ValidationIssue]:
    """Contract checks: date order, both parties present, signature presence."""
    issues: list[ValidationIssue] = []

    eff = _parse_iso(fields.effective_date)
    exp = _parse_iso(fields.expiration_date)
    if eff and exp and exp <= eff:
        issues.append(
            ValidationIssue(
                field="expiration_date",
                message=f"expiration_date {fields.expiration_date} is not after effective_date {fields.effective_date}.",
            )
        )

    if len(fields.effective_parties) < 2:
        issues.append(
            ValidationIssue(
                field="party_names",
                message="A contract must name at least two parties.",
            )
        )

    # Missing signatures are suspicious but not necessarily invalid -> warning.
    if fields.signatures_present is False:
        issues.append(
            ValidationIssue(
                field="signatures_present",
                message="No signatures detected on the contract.",
                severity="warning",
            )
        )
    return issues


def _check_id_document(fields: ExtractedFields, rules: Rules) -> list[ValidationIssue]:
    """ID checks: not expired, and id_number well-formed for its id_type."""
    issues: list[ValidationIssue] = []

    expiry = _parse_iso(fields.expiry_date)
    if expiry and expiry < date.today():
        issues.append(
            ValidationIssue(
                field="expiry_date",
                message=f"ID expired on {fields.expiry_date}.",
            )
        )

    if fields.id_type and fields.id_number:
        pattern = rules.id_number_formats.get(fields.id_type.lower())
        if pattern and not re.match(pattern, fields.id_number.strip().upper()):
            issues.append(
                ValidationIssue(
                    field="id_number",
                    message=f"ID number does not match the expected format for {fields.id_type}.",
                    severity="warning",
                )
            )
    return issues


def _check_dates(fields: ExtractedFields) -> list[ValidationIssue]:
    """Validate that any populated date fields parse as ISO ``YYYY-MM-DD``."""
    issues: list[ValidationIssue] = []
    date_fields = [
        "invoice_date",
        "due_date",
        "effective_date",
        "expiration_date",
        "date_of_birth",
        "expiry_date",
    ]
    for name in date_fields:
        value = getattr(fields, name, None)
        if not value:
            continue
        if _parse_iso(value) is None:
            issues.append(
                ValidationIssue(
                    field=name,
                    message=f"Field '{name}' value '{value}' is not a valid ISO date.",
                )
            )
    return issues


# Currencies whose countries write the day before the month.
_DAY_FIRST_CURRENCIES = frozenset({"EUR", "GBP", "INR", "NAD", "ZAR", "ZMW"})


def _warning(field: str, message: str) -> ValidationIssue:
    return ValidationIssue(field=field, message=message, severity="warning")


def _check_date_order(fields: ExtractedFields, numeric_dates: list[list[int]]) -> list[ValidationIssue]:
    """Catch day and month swapped in a date such as 12/06/2025."""
    ambiguous = [(a, b, y) for a, b, y in numeric_dates if a <= 12 and b <= 12 and a != b]
    if not ambiguous:
        return []
    # Another date on the page can prove the order; if none does, the currency may.
    day_first = any(a > 12 >= b for a, b, _ in numeric_dates)
    month_first = any(b > 12 >= a for a, b, _ in numeric_dates)
    if not day_first and not month_first:
        day_first = (fields.currency or "").upper() in _DAY_FIRST_CURRENCIES
    if day_first == month_first:
        return [_warning("invoice_date", "A date on the document can be read two ways.")]

    right = {date(y, b, a) if day_first else date(y, a, b) for a, b, y in ambiguous}
    swapped = {date(y, a, b) if day_first else date(y, b, a) for a, b, y in ambiguous}
    return [
        _warning(name, f"{name} {value} has day and month the other way round from the document.")
        for name in ("invoice_date", "due_date")
        if (value := getattr(fields, name)) and _parse_iso(value) in swapped - right
    ]


def _check_tax_rate(fields: ExtractedFields, rates: list[float], tolerance: float) -> list[ValidationIssue]:
    """Compare the tax charged with the one rate printed on the document."""
    # With several rates there is no single right amount.
    if len(rates) != 1 or fields.tax_amount is None:
        return []
    rate = rates[0] / 100
    # Only the lines marked with this rate are taxed when others are zero-rated.
    at_rate = sum(i.effective_total for i in fields.line_items if i.tax_rate == rates[0])
    bases = [sum(item.effective_total for item in fields.line_items), fields.subtotal or 0.0]
    extras = (fields.shipping or 0.0, -(fields.discount or 0.0))
    bases += [base + extra for base in bases for extra in (*extras, sum(extras))]
    expected = [base * rate for base in [*bases, at_rate] if base]
    if (total := fields.effective_total) is not None:
        expected.append(total * rate / (1 + rate))  # tax already inside the total
    allowed = max(tolerance, abs(fields.tax_amount) * 0.002)  # rounding line by line
    if not expected or any(abs(value - fields.tax_amount) <= allowed for value in expected):
        return []
    return [_warning("tax_amount", f"Tax {fields.tax_amount} is not {rates[0]}% of the amounts.")]


def _check_amounts_written(fields: ExtractedFields, numbers: list[float]) -> list[ValidationIssue]:
    """Catch an amount that was misread or worked out instead of copied."""
    amounts = {
        "subtotal": fields.subtotal,
        "tax_amount": fields.tax_amount,
        "shipping": fields.shipping,
        "discount": fields.discount,
        "total_amount": fields.effective_total,
    }
    return [
        _warning(name, f"{name} {value} is not written on the document.")
        for name, value in amounts.items()
        # A zero is often implied rather than written.
        if value and not any(abs(abs(value) - number) < 0.005 for number in numbers)
    ]


def _check_against_text(
    fields: ExtractedFields, facts: dict[str, Any], rules: Rules
) -> list[ValidationIssue]:
    """Compare the extraction with what the document's own text says."""
    issues: list[ValidationIssue] = []
    if len(currencies := facts.get("currencies", [])) > 1:
        issues.append(
            _warning("currency", f"More than one currency on the document: {', '.join(currencies)}.")
        )
    if facts.get("withholding"):
        issues.append(
            _warning("total_amount", "Withholding tax is mentioned; check which amount is payable.")
        )
    if facts.get("credit_note"):
        issues.append(
            _warning("total_amount", "The document mentions a credit note; it may not be payable.")
        )
    tolerance = rules.doc_type_rules("invoice").get("total_tolerance", 0.01)
    issues += _check_tax_rate(fields, facts.get("tax_rates", []), tolerance)
    issues += _check_date_order(fields, facts.get("numeric_dates", []))
    if (numbers := facts.get("numbers")) is not None:
        issues += _check_amounts_written(fields, numbers)
    return issues


def validate_fields(
    fields: ExtractedFields,
    doc_type: DocumentType,
    rules: Rules,
    facts: dict[str, Any] | None = None,
) -> list[ValidationIssue]:
    """Apply the business rules for ``doc_type``. Needs no model and no file."""
    issues = _check_required_fields(fields, rules.required_fields(doc_type.value))
    issues += _check_required_fields(fields, rules.review_fields(doc_type.value), "warning")
    issues += _check_dates(fields)
    if doc_type == DocumentType.INVOICE:
        issues += _check_invoice(fields, rules)
        issues += _check_against_text(fields, facts or {}, rules)
    elif doc_type == DocumentType.CONTRACT:
        issues += _check_contract(fields)
    elif doc_type == DocumentType.ID_DOCUMENT:
        issues += _check_id_document(fields, rules)
    return issues


def validator_node(
    state: AgentState,
    rules: Rules | None = None,
    settings: Settings | None = None,
) -> AgentState:
    """Validate extracted fields against business rules.

    Args:
        state: Current graph state. Must contain ``fields`` and ``document_type``.
        rules: Optional injected rule set (used in tests).
        settings: Optional injected settings (used in tests).

    Returns:
        A partial state update containing ``validation_issues`` and any
        appended grounding ``security_findings``.
    """
    settings = settings or get_settings()
    rules = rules or get_rules(settings.smartingest_rules_path)
    job_id = state.get("job_id", "?")
    doc_type = state.get("document_type", DocumentType.UNKNOWN)
    fields = state.get("fields", ExtractedFields())

    issues = validate_fields(fields, doc_type, rules, state.get("document_facts"))

    errors = [i for i in issues if i.severity == "error"]
    logger.info(
        "[%s] Validation produced %d issue(s) (%d error, %d warning)",
        job_id,
        len(issues),
        len(errors),
        len(issues) - len(errors),
    )

    # Post-extraction guardrail: ensure extracted values are grounded in the
    # source. Appended to the existing security findings from the entry scan.
    updates: AgentState = {"validation_issues": issues}
    if settings.smartingest_enable_guardrails:
        source_text = read_text_source(state.get("file_path", ""))
        extra_findings = check_grounding(fields, source_text)
        extra_findings += detect_sensitive_fields(fields)
        if extra_findings:
            existing = list(state.get("security_findings", []))
            logger.info(
                "[%s] Post-extraction guardrails raised %d finding(s).",
                job_id,
                len(extra_findings),
            )
            updates["security_findings"] = existing + extra_findings

    return updates


def needs_retry(state: AgentState, settings: Settings | None = None) -> str:
    """Conditional-edge function: decide whether to re-run the Extractor.

    A retry happens only when extraction confidence is below the configured
    floor *and* we still have retry budget left. Otherwise control proceeds to
    the Router, as it always does after a pipeline error.

    Returns:
        ``"extractor"`` to retry, or ``"router"`` to continue.
    """
    # A failed call leaves ``attempts`` and the previous confidence unchanged,
    # so retrying here would loop forever. The job goes to review either way.
    if state.get("error"):
        return "router"

    settings = settings or get_settings()
    confidence = state.get("extraction_confidence", 1.0)
    attempts = state.get("attempts", 0)

    if confidence < settings.smartingest_min_confidence and attempts <= settings.smartingest_max_retries:
        logger.info(
            "[%s] Low confidence (%.2f < %.2f), retrying extraction (attempt %d).",
            state.get("job_id", "?"),
            confidence,
            settings.smartingest_min_confidence,
            attempts + 1,
        )
        return "extractor"
    return "router"
