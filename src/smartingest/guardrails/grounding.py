"""Grounding check — a cheap hallucination guard.

After extraction, verify that key string/number values actually appear in the
source document. An extracted ``total_amount`` or ``invoice_number`` that is
nowhere in the source is a strong hallucination signal and should be reviewed
rather than auto-approved.

This only runs meaningfully on text-readable sources; for binary documents
(images/PDF passed straight to vision) the source text may be empty, in which
case grounding is skipped.
"""

from __future__ import annotations

import re

from smartingest.models import ExtractedFields, SecurityCategory, SecurityFinding

# Fields worth grounding (high-impact, usually copied verbatim from the doc).
_GROUNDED_STRING_FIELDS = ["vendor_name", "invoice_number", "candidate_name", "id_number"]
_GROUNDED_NUMERIC_FIELDS = ["total_amount", "contract_value"]


# A run of digits with separators ("1,500.00"), or digits grouped by spaces
# ("1 500,00").
_NUMBER = re.compile(r"\d[\d.,]*")
_SPACED_NUMBER = re.compile(r"(?<!\d)\d{1,3}(?: \d{3})+(?:[.,]\d{1,2})?(?!\d)")
# Thousands groups: Western (1,234,567) or Indian (12,34,567).
_GROUPED = re.compile(r"\d{1,3}(?:[.,]\d{2,3})*[.,]\d{3}")


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text).lower()


def numbers_in(text: str) -> set[float]:
    """Every number written in the text, whichever separator style it uses."""
    text = re.sub("[\u00a0\u2009\u202f]", " ", text)  # thousands may be split by these
    tokens = _NUMBER.findall(text)
    tokens += [t.replace(" ", "") for t in _SPACED_NUMBER.findall(text)]
    found: set[float] = set()
    for token in tokens:
        token = token.rstrip(".,")
        if token.isdigit() or _GROUPED.fullmatch(token):
            found.add(float(re.sub(r"[.,]", "", token)))
        # The last separator is a decimal mark, unless it is a comma followed by
        # three digits, which is a thousands group.
        whole, mark, decimals = re.fullmatch(r"(.*?)([.,]?)(\d+)", token).groups()
        if mark and not (mark == "," and len(decimals) == 3):
            found.add(float(f"{re.sub(r'[.,]', '', whole)}.{decimals}"))
    return found


def check_grounding(fields: ExtractedFields, source_text: str) -> list[SecurityFinding]:
    """Flag extracted values that do not appear in the source text.

    Args:
        fields: Structured fields produced by the Extractor.
        source_text: Text of the source document (empty for opaque binaries).

    Returns:
        ``warning``-severity findings for ungrounded values (empty if all
        present, or if the source text is unavailable).
    """
    if not source_text:
        return []

    haystack = _normalize(source_text)
    findings: list[SecurityFinding] = []

    for name in _GROUNDED_STRING_FIELDS:
        value = getattr(fields, name, None)
        if value and _normalize(str(value)) not in haystack:
            findings.append(
                SecurityFinding(
                    category=SecurityCategory.GROUNDING,
                    message=f"Extracted '{name}' not found verbatim in source.",
                    severity="warning",
                    detail=f"{name}={value}",
                )
            )

    source_numbers = numbers_in(source_text)
    for name in _GROUNDED_NUMERIC_FIELDS:
        value = getattr(fields, name, None)
        if value is None:
            continue
        if not any(abs(abs(value) - number) < 0.005 for number in source_numbers):
            findings.append(
                SecurityFinding(
                    category=SecurityCategory.GROUNDING,
                    message=f"Extracted '{name}' value not found in source.",
                    severity="warning",
                    detail=f"{name}={value}",
                )
            )

    return findings
