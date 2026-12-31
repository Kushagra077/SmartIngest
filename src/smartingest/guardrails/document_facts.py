"""Plain facts read from a document's own text, for checks on the extraction.

The extractor can read a document wrongly and still be sure of itself. These are
found by pattern, not by the model that extracted the fields, and the Validator
compares them with what was extracted. They can only send a document to a
person, never approve one.
"""

from __future__ import annotations

import re
from typing import Any

from smartingest.guardrails.grounding import numbers_in

# Larger numbers are account, card and phone numbers, which are not kept.
_MAX_AMOUNT = 1e9

# Codes that are not also common words, so "ALL" and "TRY" are left out.
_CURRENCY = re.compile(
    r"\b(AED|AUD|BWP|CAD|CHF|CNY|DKK|EUR|GBP|GHS|HKD|INR|JPY|KES|MUR|MZN|NAD|NGN|NOK|NZD|SEK|SGD"
    r"|TZS|UGX|USD|ZAR|ZMW)\b"
)
_WITHHOLDING = re.compile(r"\bwith-?holding\b|\bWHT\b|\bW\.H\.T\b", re.IGNORECASE)
# A credit note takes money off a bill, so it is never an invoice to pay.
_CREDIT_NOTE = re.compile(r"\bcredit[\s-]*(?:note|memo)\b", re.IGNORECASE)
_TAX = r"(?:VAT|GST|sales tax|tax|TVA|MwSt|BTW)"
_PERCENT = r"(\d{1,2}(?:[.,]\d{1,3})?)\s*%"
_TAX_RATE = re.compile(rf"\b{_TAX}\b[^\n%\d]{{0,12}}{_PERCENT}|{_PERCENT}\s*{_TAX}\b", re.IGNORECASE)
# Dates written with the year last, the only kind with two readings.
_DATE = re.compile(r"(?<![\d./-])(\d{1,2})([./-])(\d{1,2})\2((?:19|20)\d{2}|\d{2})(?![\d./-])")


def read_document_facts(text: str) -> dict[str, Any]:
    """Currencies, withholding, credit note wording, tax rates, numeric dates and numbers in ``text``."""
    if not text:
        return {}
    rates = {
        float((match[1] or match[2]).replace(",", "."))
        for line in text.splitlines()
        if not _WITHHOLDING.search(line)
        for match in _TAX_RATE.finditer(line)
    }
    return {
        "currencies": sorted(set(_CURRENCY.findall(text))),
        "withholding": bool(_WITHHOLDING.search(text)),
        "credit_note": bool(_CREDIT_NOTE.search(text)),
        "tax_rates": sorted(rates),
        "numbers": sorted(n for n in numbers_in(text) if n < _MAX_AMOUNT),
        # [first number, second number, year], in the order written
        "numeric_dates": [
            [int(m[1]), int(m[3]), int(m[4]) + (2000 if len(m[4]) == 2 else 0)]
            for m in _DATE.finditer(text)
            # 12-34-56 is a bank sort code, not a date
            if not (len(m[4]) == 2 and m[2] == "-")
        ],
    }
