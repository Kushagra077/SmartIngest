"""Router agent — turns validation results into a final routing action.

Per the architecture, routing is a **deterministic conditional decision**, not
an LLM call. Given the document type, confidences and validation issues it
chooses exactly one of: auto-approve, flag-for-review, or reject-with-reason.
"""

from __future__ import annotations

from smartingest.config import Settings, get_settings
from smartingest.guardrails import is_scannable
from smartingest.logging_config import get_logger
from smartingest.models import (
    DocumentType,
    ExtractedFields,
    RouteDecision,
    SecurityCategory,
)
from smartingest.rules import Rules, get_rules
from smartingest.state import AgentState

logger = get_logger(__name__)

_MOCK_UNREADABLE_REASON = (
    "Mock mode can't read PDFs, images or other binary files. Set GEMINI_API_KEY "
    "and SMARTINGEST_MOCK_LLM=false to process this one. Guardrails were skipped."
)


def route_decision(
    state: AgentState,
    rules: Rules,
    settings: Settings,
) -> tuple[RouteDecision, str]:
    """Compute the routing decision and a human-readable reason.

    Decision order (first match wins):
      1. Upstream error (e.g. API outage)   -> FLAG_FOR_REVIEW
      2. Mock mode and an unreadable file   -> FLAG_FOR_REVIEW
      3. Unknown type                       -> REJECT
      4. Other security errors              -> REJECT
      5. Any error-severity validation issue -> REJECT
      6. Suspected prompt injection, security warnings (grounding or a
         skipped scan; not PII),
         amount over the cap for its currency or a currency with no cap,
         warnings, or
         borderline confidence              -> FLAG_FOR_REVIEW
      7. Auto-approval turned off           -> FLAG_FOR_REVIEW
      8. Otherwise                          -> AUTO_APPROVE
    """
    issues = state.get("validation_issues", [])
    errors = [i for i in issues if i.severity == "error"]
    warnings = [i for i in issues if i.severity == "warning"]
    security = state.get("security_findings", [])
    injection = [s for s in security if s.category == SecurityCategory.INJECTION]
    security_errors = [
        s for s in security if s.severity == "error" and s.category != SecurityCategory.INJECTION
    ]
    # PII is informational (it drives redaction, not routing); other security
    # warnings (grounding, or a skipped scan) do warrant human review.
    security_warnings = [
        s
        for s in security
        if s.severity == "warning" and s.category != SecurityCategory.PII
    ]
    doc_type = state.get("document_type", DocumentType.UNKNOWN)
    fields = state.get("fields", ExtractedFields())

    # An outage says nothing about the document, so a person decides instead of
    # the pipeline rejecting it. The job itself is still marked as failed.
    if state.get("error"):
        return RouteDecision.FLAG_FOR_REVIEW, f"Pipeline error: {state['error']}"

    file_path = state.get("file_path")
    if (
        settings.use_mock_llm
        and file_path
        and not is_scannable(file_path, state.get("mime_type", "text/plain"))
    ):
        return RouteDecision.FLAG_FOR_REVIEW, _MOCK_UNREADABLE_REASON

    if doc_type == DocumentType.UNKNOWN:
        return RouteDecision.REJECT, "Document type could not be determined."

    if security_errors:
        summary = "; ".join(s.message for s in security_errors)
        return RouteDecision.REJECT, f"Security errors: {summary}"

    if errors:
        summary = "; ".join(f"{i.field}: {i.message}" for i in errors)
        return RouteDecision.REJECT, f"Validation errors: {summary}"

    # A pattern match can be a harmless sentence, so a person decides. It is never
    # auto-approved.
    if held := injection + security_warnings:
        summary = "; ".join(s.message for s in held)
        return RouteDecision.FLAG_FOR_REVIEW, f"Security review required: {summary}"

    # Large invoices always need a human, even when otherwise clean. So does a
    # currency with no cap, where "large" can't be judged.
    if doc_type == DocumentType.INVOICE and fields.total_amount is not None:
        max_amount = rules.max_invoice_amount(fields.currency)
        currency = fields.currency or "unknown"
        if max_amount is None:
            return (
                RouteDecision.FLAG_FOR_REVIEW,
                f"No auto-approve cap for currency {currency}.",
            )
        if fields.total_amount > max_amount:
            return (
                RouteDecision.FLAG_FOR_REVIEW,
                f"Invoice total {fields.total_amount} {currency} exceeds "
                f"auto-approve cap {max_amount}.",
            )

    if warnings:
        summary = "; ".join(f"{i.field}: {i.message}" for i in warnings)
        return RouteDecision.FLAG_FOR_REVIEW, f"Warnings require review: {summary}"

    if state.get("classification_confidence", 1.0) < settings.smartingest_min_confidence:
        return (
            RouteDecision.FLAG_FOR_REVIEW,
            "Classification confidence below threshold; manual confirmation advised.",
        )

    # Still low after the retry budget is spent: never approve a guess.
    if state.get("extraction_confidence", 1.0) < settings.smartingest_min_confidence:
        return (
            RouteDecision.FLAG_FOR_REVIEW,
            "Extraction confidence below threshold; check the extracted fields.",
        )

    if not settings.auto_approve:
        return (
            RouteDecision.FLAG_FOR_REVIEW,
            "All checks passed, but auto-approval is off, so a person confirms.",
        )

    return RouteDecision.AUTO_APPROVE, "All checks passed."


def router_node(
    state: AgentState,
    rules: Rules | None = None,
    settings: Settings | None = None,
) -> AgentState:
    """Terminal node: record the routing decision in the state.

    Returns:
        A partial state update with ``route`` and ``route_reason``.
    """
    settings = settings or get_settings()
    rules = rules or get_rules(settings.smartingest_rules_path)

    decision, reason = route_decision(state, rules, settings)
    logger.info("[%s] Routed to %s: %s", state.get("job_id", "?"), decision.value, reason)
    return {"route": decision, "route_reason": reason}
