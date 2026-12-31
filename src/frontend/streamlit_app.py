"""Streamlit frontend for SmartIngest.

Upload a document, watch the pipeline run in real time (by polling the FastAPI
backend), and inspect the extracted fields, validation issues and final
routing decision.

Run with:
    streamlit run src/frontend/streamlit_app.py
"""

from __future__ import annotations

import mimetypes
import os
import time
from pathlib import Path

import requests
import streamlit as st

from smartingest.guardrails import mask_value, redact_pii
from smartingest.models import SENSITIVE_FIELD_NAMES

API_URL = os.environ.get("SMARTINGEST_API_URL", "http://localhost:8000")
API_KEY = os.environ.get("SMARTINGEST_API_KEY", "")
HEADERS = {"X-API-Key": API_KEY} if API_KEY else {}
# How long to wait for one document. A local model without a GPU needs longer.
WAIT_SECONDS = float(os.environ.get("SMARTINGEST_UI_WAIT_SECONDS", "240"))
# Set on the public demo to warn visitors before they upload anything.
IS_DEMO = os.environ.get("SMARTINGEST_DEMO", "").lower() == "true"

# Bundled documents a visitor can try without uploading their own file. Paths
# are resolved relative to the repo root so they work locally and in Docker.
_ROOT = Path(__file__).resolve().parents[2]
SAMPLE_DOCS: dict[str, str] = {
    "🧾 Clean invoice → auto-approve": "data/samples/invoice_acme.txt",
    "📷 Scanned invoice (image)": "data/samples/invoice_scan.png",
    "🏷️ Unknown vendor → flag for review": "data/samples/invoice_unknown_vendor.txt",
    "🛡️ Injection attempt → flag for review": "data/eval/docs/invoice_injection.txt",
    "📇 Résumé → auto-approve": "data/samples/resume_jane.txt",
}

ROUTE_STYLE = {
    "auto_approve": ("✅ Auto-approved", "success"),
    "flag_for_review": ("⚠️ Flagged for review", "warning"),
    "reject": ("❌ Rejected", "error"),
}

PIPELINE_STAGES = ["Classifier", "Extractor", "Validator", "Router"]


def backend_online(wait_seconds: float) -> bool:
    """Whether the API answers, giving a sleeping free-tier service time to wake."""
    deadline = time.time() + wait_seconds
    while True:
        try:
            if requests.get(f"{API_URL}/healthz", timeout=10).status_code == 200:
                return True
        except requests.RequestException:
            pass
        if time.time() >= deadline:
            return False
        time.sleep(2)


def upload_document(name: str, data: bytes, mime: str) -> str | None:
    """Upload raw bytes and return the job_id, or None on failure."""
    try:
        resp = requests.post(
            f"{API_URL}/upload",
            files={"file": (name, data, mime or "application/octet-stream")},
            headers=HEADERS,
            timeout=30,
        )
        resp.raise_for_status()
    except requests.RequestException as exc:
        if getattr(exc.response, "status_code", None) == 429:
            st.warning("Rate limit reached — please wait a moment and retry.")
        else:
            st.error(f"Upload failed: {exc}")
        return None
    return resp.json()["job_id"]


def run_and_render(name: str, data: bytes, mime: str, reveal: bool) -> None:
    """Upload a document, poll to completion, and render the result."""
    job_id = upload_document(name, data, mime)
    if job_id:
        st.caption(f"Job ID: `{job_id}`")
        result = poll_result(job_id, st.empty())
        if result:
            render_result(result, redact=not reveal)


def poll_result(job_id: str, placeholder, timeout: float = WAIT_SECONDS) -> dict | None:
    """Poll /status until the job finishes, animating a progress bar."""
    deadline = time.time() + timeout
    progress = placeholder.progress(0, text="Queued…")
    step = 0
    while time.time() < deadline:
        try:
            reply = requests.get(f"{API_URL}/status/{job_id}", headers=HEADERS, timeout=10)
            reply.raise_for_status()
            status = reply.json()
        except requests.RequestException as exc:
            st.error(f"Status check failed: {exc}")
            return None

        state = status["status"]
        step = min(step + 1, len(PIPELINE_STAGES))
        label = PIPELINE_STAGES[step - 1] if state == "running" else state.title()
        progress.progress(step / (len(PIPELINE_STAGES) + 1), text=f"{label}…")

        if state in ("completed", "failed"):
            progress.progress(1.0, text="Done")
            result = requests.get(f"{API_URL}/results/{job_id}", headers=HEADERS, timeout=10)
            return result.json() if result.status_code == 200 else status
        time.sleep(0.4)

    st.error("Timed out waiting for the pipeline.")
    return None


def redact_fields(value, key=None):
    """Recursively redact PII from extracted fields for safe display.

    Sensitive named fields (``id_number``, ``date_of_birth``,
    ``vendor_bank_details``) are masked to their last 4 characters; every other
    string value is scrubbed of free-text PII (emails, phones, SSNs, cards).
    """
    if isinstance(value, dict):
        return {k: redact_fields(v, k) for k, v in value.items()}
    if isinstance(value, list):
        return [redact_fields(v, key) for v in value]
    if isinstance(value, str):
        if key in SENSITIVE_FIELD_NAMES:
            return mask_value(value)
        return redact_pii(value)
    return value


def render_result(result: dict, redact: bool = True) -> None:
    """Render the final pipeline result.

    Args:
        result: The pipeline result payload from the API.
        redact: When ``True`` (default), mask PII in the extracted fields.
    """
    route = result.get("route")
    label, kind = ROUTE_STYLE.get(route, ("Unknown", "info"))
    getattr(st, kind)(f"{label} — {result.get('route_reason', '')}")

    col1, col2, col3 = st.columns(3)
    col1.metric("Document type", result.get("document_type", "?"))
    col2.metric("Classification conf.", f"{result.get('classification_confidence', 0):.0%}")
    col3.metric("Extraction conf.", f"{result.get('extraction_confidence', 0):.0%}")

    st.subheader("Extracted fields")
    fields = {k: v for k, v in (result.get("fields") or {}).items() if v not in (None, [], {}, "")}
    if redact:
        fields = redact_fields(fields)
        st.caption("🔒 PII is masked. Toggle *Reveal sensitive values* in the sidebar to show raw data.")
    st.json(fields)

    issues = result.get("validation_issues") or []
    if issues:
        st.subheader("Validation issues")
        for issue in issues:
            icon = "🟥" if issue["severity"] == "error" else "🟨"
            st.write(f"{icon} **{issue['field']}** — {issue['message']}")

    if result.get("retries"):
        st.caption(f"Extraction retries: {result['retries']}")

    usage = result.get("usage") or {}
    if usage.get("calls"):
        cost = usage.get("cost_usd")
        parts = [
            f"{usage['seconds']:.1f} s",
            f"{usage['calls']} model calls ({', '.join(usage['models'])})",
            f"{usage['input_tokens'] + usage['output_tokens']:,} tokens",
        ]
        if cost is not None:
            parts.append(f"${cost:.4f} at paid-tier prices")
        st.caption(" · ".join(parts))


def main() -> None:
    st.set_page_config(page_title="SmartIngest", page_icon="📄", layout="centered")
    st.title("📄 SmartIngest")
    st.caption("Agentic document intelligence — classify · extract · validate · route")
    if IS_DEMO:
        st.info(
            "This is a public demo. Use the samples or a made-up document, never a confidential "
            "one: files go to Google's Gemini API and are deleted from this server within the hour."
        )

    with st.sidebar:
        st.markdown(f"**Backend:** `{API_URL}`")
        with st.spinner("Waking the backend, this can take a minute…" if IS_DEMO else "Checking…"):
            online = backend_online(wait_seconds=120 if IS_DEMO else 0)
        if online:
            st.success("Backend online")
        else:
            st.error("Backend unreachable")
        st.markdown("---")
        reveal = st.toggle(
            "Reveal sensitive values",
            value=False,
            help="When off, emails, phones, IDs and bank details are masked in the results.",
        )
        st.markdown("---")
        st.markdown(
            "Try a `.txt` invoice like:\n\n"
            "```\nINVOICE\nVendor: Acme Corp\nInvoice #: INV-1\n"
            "Date: 2026-01-15\n1 x Item @ $50.00 = $50.00\nTotal: $50.00\n```"
        )

    uploaded = st.file_uploader(
        "Upload a document (PDF, image, or text)",
        type=["pdf", "png", "jpg", "jpeg", "txt"],
    )
    if uploaded and st.button("Run pipeline", type="primary"):
        run_and_render(
            uploaded.name, uploaded.getvalue(), uploaded.type or "", reveal
        )

    st.markdown("**…or try a bundled sample:**")
    cols = st.columns(2)
    for i, (label, rel_path) in enumerate(SAMPLE_DOCS.items()):
        if cols[i % 2].button(label, use_container_width=True):
            path = _ROOT / rel_path
            try:
                data = path.read_bytes()
            except OSError:
                st.error(f"Sample not found: {rel_path}")
            else:
                mime = mimetypes.guess_type(path.name)[0] or "text/plain"
                run_and_render(path.name, data, mime, reveal)


if __name__ == "__main__":
    main()
