"""The typed state object threaded through the LangGraph pipeline.

LangGraph passes a single mutable state dict between nodes. Using a
``TypedDict`` gives us editor/type-checker support and documents exactly which
keys each node may read or write.
"""

from __future__ import annotations

from typing import Any, TypedDict

from smartingest.models import (
    DocumentType,
    ExtractedFields,
    RouteDecision,
    SecurityFinding,
    ValidationIssue,
)


class AgentState(TypedDict, total=False):
    """Shared state for the document-processing graph.

    Keys are populated progressively:
      * ``Classifier`` sets ``document_type`` / ``classification_confidence``
      * ``Extractor`` sets ``fields`` / ``extraction_confidence``
      * ``Validator`` sets ``validation_issues`` and may loop back for a retry
      * ``Router`` sets ``route`` / ``route_reason``
    """

    # --- Inputs (set before the graph runs) ---
    job_id: str
    file_path: str
    mime_type: str

    # --- Classifier outputs ---
    document_type: DocumentType
    classification_confidence: float

    # --- Extractor outputs ---
    fields: ExtractedFields
    extraction_confidence: float

    # --- Guardrail outputs (entry scan + grounding check) ---
    security_findings: list[SecurityFinding]

    # Read from the document's text, for the Validator to compare with ``fields``.
    document_facts: dict[str, Any]

    # --- Validator outputs ---
    validation_issues: list[ValidationIssue]
    attempts: int

    # --- Router outputs ---
    route: RouteDecision
    route_reason: str

    # --- Error channel ---
    error: str
