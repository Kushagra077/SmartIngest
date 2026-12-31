"""Guardrail node — the security entry point of the pipeline.

Runs *before* the Classifier. It gets the document's text and applies the
input-trust guardrails: prompt-injection scanning and PII detection. Text files
are read directly; for PDFs and images the model writes the text out first. If
no text can be had, a warning says the scan was skipped, so the document can't
be auto-approved. Findings are written to ``security_findings`` so downstream
nodes — especially the Router — can act on them.

The grounding check is a separate, post-extraction guardrail and lives in the
Validator (it needs the extracted fields).
"""

from __future__ import annotations

from smartingest.config import Settings, get_settings
from smartingest.guardrails import (
    detect_pii,
    is_scannable,
    read_document_facts,
    read_text_source,
    scan_for_injection,
)
from smartingest.llm import LLMClient, LLMError, get_llm_client
from smartingest.logging_config import get_logger
from smartingest.models import SecurityCategory, SecurityFinding
from smartingest.state import AgentState

logger = get_logger(__name__)


def _document_text(state: AgentState, settings: Settings, llm: LLMClient | None) -> str:
    """Return the text to scan, or ``""`` if none can be had."""
    file_path = state["file_path"]
    mime_type = state.get("mime_type", "text/plain")
    if is_scannable(file_path, mime_type):
        return read_text_source(file_path)
    # Only what the model reads visually is worth transcribing.
    if not (mime_type.startswith("image/") or mime_type == "application/pdf"):
        return ""
    try:
        llm = llm or get_llm_client(settings)
        return llm.transcribe(file_path, mime_type).strip()
    except LLMError as exc:
        logger.warning("[%s] Transcription failed: %s", state.get("job_id", "?"), exc)
        return ""


def guardrail_node(
    state: AgentState,
    settings: Settings | None = None,
    llm: LLMClient | None = None,
) -> AgentState:
    """Scan the input document for injection and PII before processing.

    Returns:
        A partial state update with ``security_findings`` and, when there is
        text, ``document_facts``.
    """
    settings = settings or get_settings()
    job_id = state.get("job_id", "?")

    if not settings.smartingest_enable_guardrails:
        return {"security_findings": []}

    text = _document_text(state, settings, llm)
    if not text:  # nothing was checked, so say so
        logger.warning("[%s] Guardrail scan skipped: no readable text.", job_id)
        skipped = SecurityFinding(
            category=SecurityCategory.INPUT,
            message="Guardrails skipped: no readable text could be taken from this file.",
            severity="warning",
            detail=f"mime_type={state.get('mime_type', 'text/plain')}",
        )
        return {"security_findings": [skipped]}

    findings = scan_for_injection(text) + detect_pii(text)

    if findings:
        logger.info("[%s] Guardrail scan raised %d finding(s).", job_id, len(findings))
    return {"security_findings": findings, "document_facts": read_document_facts(text)}
