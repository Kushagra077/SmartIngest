"""Tests for the checks that compare an extraction with the document's own text."""

from __future__ import annotations

import pytest

from smartingest.agents.validator import validate_fields
from smartingest.guardrails import read_document_facts
from smartingest.models import DocumentType, ExtractedFields, LineItem


def _flagged(rules, text, **fields):
    """Names of the fields warned about for an otherwise clean invoice."""
    invoice = {
        "vendor_name": "Acme Corp",
        "invoice_number": "INV-1",
        "invoice_date": "2026-01-15",
        "total_amount": 115.0,
        "subtotal": 100.0,
        "tax_amount": 15.0,
        "currency": "ZAR",
        **fields,
    }
    facts = read_document_facts(text)
    facts.pop("numbers", None)  # the amounts check is tested on its own below
    issues = validate_fields(ExtractedFields(**invoice), DocumentType.INVOICE, rules, facts)
    return [issue.field for issue in issues]


def _not_written(rules, text, **fields):
    """Names of the amounts reported as not written in ``text``."""
    facts = read_document_facts(text)
    issues = validate_fields(ExtractedFields(**fields), DocumentType.INVOICE, rules, facts)
    return [issue.field for issue in issues if "not written" in issue.message]


def test_facts_are_read_from_the_text():
    facts = read_document_facts(
        "Date: 16/03/2026\nTOTAL USD 10.00\nPAYABLE NAD 180.00\nVAT 15% NAD 23.00\n"
        "Less: Withholding tax 10%\nSort code 12-34-56, ref 2026/01/24, paid 05/06/25"
    )
    assert {10.0, 180.0, 23.0} <= set(facts.pop("numbers"))
    assert facts == {
        "currencies": ["NAD", "USD"],
        "withholding": True,
        "credit_note": False,
        "tax_rates": [15.0],  # the withholding rate is not a tax on the sale
        "numeric_dates": [[16, 3, 2026], [5, 6, 2025]],
    }


@pytest.mark.parametrize("text", ["", "TOTAL ZAR 115.00\nVAT 15% ZAR 15.00\nDate 16/03/2026"])
def test_a_plain_invoice_raises_nothing(rules, text):
    assert _flagged(rules, text) == []


def test_two_currencies_and_withholding_are_flagged(rules):
    assert _flagged(rules, "TOTAL USD 7.00, payable ZAR 115.00") == ["currency"]
    assert _flagged(rules, "Less: Withholding tax 10%") == ["total_amount"]


@pytest.mark.parametrize(
    "text,fields,flagged",
    [
        ("VAT 15%", {}, False),
        ("15% VAT", {"tax_amount": 10.0, "total_amount": 110.0}, True),
        ("VAT 15% included", {"subtotal": None, "total_amount": 115.0}, False),
        # Two rates on one invoice: there is no single right amount.
        ("VAT 15%\nVAT 0%", {"tax_amount": 10.0, "total_amount": 110.0}, False),
    ],
)
def test_tax_must_match_the_printed_rate(rules, text, fields, flagged):
    assert ("tax_amount" in _flagged(rules, text, **fields)) is flagged


@pytest.mark.parametrize(
    "dates,currency,read,flagged",
    [
        # 12/20 proves the month comes first, so 12/06 is 6 December.
        ("12/06/2025 due 12/20/2025", "USD", "2025-06-12", ["invoice_date"]),
        ("12/06/2025 due 12/20/2025", "USD", "2025-12-06", []),
        # Nothing on the page proves it; a rand invoice writes the day first.
        ("03/04/2026", "ZAR", "2026-04-03", []),
        ("03/04/2026", "ZAR", "2026-03-04", ["invoice_date"]),
        # A dollar invoice could be either, so a person looks.
        ("03/04/2026", "USD", "2026-03-04", ["invoice_date"]),
    ],
)
def test_day_and_month_order(rules, dates, currency, read, flagged):
    assert _flagged(rules, f"Date {dates}", currency=currency, invoice_date=read) == flagged


def test_tax_on_only_the_lines_marked_with_the_rate_is_accepted(rules):
    lines = [
        LineItem(description="disbursement", amount=50.0, tax_rate=0.0),
        LineItem(description="fee", amount=100.0, tax_rate=15.0),
    ]
    fields = {"subtotal": 150.0, "total_amount": 165.0, "line_items": lines}
    assert _flagged(rules, "VAT 15% on fees", **fields) == []
    assert "tax_amount" in _flagged(rules, "VAT 15%", tax_amount=10.0, total_amount=160.0,
                                    subtotal=150.0, line_items=lines)


def test_tax_without_a_subtotal_is_flagged(rules):
    lines = [LineItem(description="x", amount=115.0)]
    assert _flagged(rules, "", subtotal=None, line_items=lines) == ["subtotal"]
    # No tax: lines that add up to the total need no subtotal.
    assert _flagged(rules, "", subtotal=None, tax_amount=None, line_items=lines) == []


def test_amounts_written_in_any_number_style_are_found(rules):
    text = "Subtotal 10 208,07\nVAT 1.531,21\nShipping 1\u00a0000.00\nTOTAL R12,739.28"
    amounts = {"subtotal": 10208.07, "tax_amount": 1531.21, "shipping": 1000.0}
    assert _not_written(rules, text, total_amount=12739.28, **amounts) == []


def test_an_amount_that_is_not_written_is_flagged(rules):
    text = "Subtotal 10208.07\nVAT 1531.21\nTOTAL 11739.28"
    fields = {"subtotal": 10208.87, "tax_amount": 1531.21, "total_amount": 11739.28}
    assert _not_written(rules, text, **fields) == ["subtotal"]
    # A zero is often implied rather than written.
    assert _not_written(rules, "TOTAL 5.00", total_amount=5.0, tax_amount=0.0) == []


def test_account_and_card_numbers_are_not_kept():
    facts = read_document_facts("Account 62845910377\nCard 4111111111111111\nTOTAL 50.00")
    assert facts["numbers"] == [50.0]


@pytest.mark.parametrize(
    "text,total,flagged",
    [
        ("CREDIT NOTE CN-7\nTOTAL 115.00", 115.0, True),
        ("Tax Credit Memo\nTOTAL 115.00", 115.0, True),
        ("TOTAL -115.00", -115.0, True),
        ("Paid by credit card\nTOTAL 115.00", 115.0, False),
    ],
)
def test_a_credit_note_goes_to_a_person(rules, text, total, flagged):
    found = _flagged(rules, text, total_amount=total, subtotal=None, tax_amount=None)
    assert ("total_amount" in found) is flagged
