"""Download the public invoice eval set and write its labels.

60 synthetic invoices (PDFs, scans, phone photos, handwriting) from the "Invoice
Extraction Benchmark v1" by InvoiceParser Pro, CC BY 4.0:
https://huggingface.co/datasets/drew-ipp/invoice-extraction-benchmark

The revision is pinned and every file is checked against the published hash. The
sample is fixed by a rule (see ``pick``), not by hand.

    uv run python scripts/fetch_public_invoices.py
"""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

REVISION = "446bab08662790cb39457792243bff5704373b95"
BASE = (
    "https://huggingface.co/datasets/drew-ipp/invoice-extraction-benchmark"
    f"/resolve/{REVISION}/corpus/v1"
)
EVAL_DIR = Path("data/eval")
DOCS_DIR = EVAL_DIR / "public"  # not in git
LABELS = EVAL_DIR / "public_invoices.jsonl"

# Documents per category. Credit notes, statements and files holding several
# invoices are left out: SmartIngest has no document type for them.
SAMPLE = {
    "clean": 10,
    "photo": 12,
    "scan": 6,
    "currency": 6,
    "tax": 6,
    "freight": 5,
    "multipage": 4,
    "handwritten": 5,
    "hard": 6,
}
# Benchmark label -> SmartIngest field.
FIELDS = {
    "vendor_name": "vendor_name",
    "invoice_number": "invoice_number",
    "invoice_date": "invoice_date",
    "due_date": "due_date",
    "currency": "currency",
    "subtotal": "subtotal",
    "tax": "tax_amount",
    "total": "total_amount",
}
MIME = {".pdf": "application/pdf", ".jpg": "image/jpeg", ".png": "image/png"}


def pick(documents: list[dict]) -> list[dict]:
    """Take each category's quota, one difficulty after the other, in hash order."""
    chosen = []
    for category, quota in SAMPLE.items():
        by_difficulty = defaultdict(list)
        for doc in sorted(documents, key=lambda d: d["sha256"]):
            if doc["category"] == category and doc["kind"] == "invoice":
                by_difficulty[doc["difficulty"]].append(doc)
        queues = [by_difficulty[level] for level in ("easy", "medium", "hard")]
        picked = []
        while len(picked) < quota:
            for queue in queues:
                if queue and len(picked) < quota:
                    picked.append(queue.pop(0))
        chosen += picked
    return chosen


def download(doc: dict) -> dict:
    """Save one document and return its label line."""
    path = DOCS_DIR / Path(doc["file"]).name
    if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest() != doc["sha256"]:
        response = requests.get(f"{BASE}/{doc['file']}", timeout=60)
        response.raise_for_status()
        if hashlib.sha256(response.content).hexdigest() != doc["sha256"]:
            raise SystemExit(f"Hash mismatch for {doc['file']}")
        path.write_bytes(response.content)

    key = doc["expected"]
    labelled = {ours: key[theirs] for theirs, ours in FIELDS.items() if theirs in key["scored"]}
    return {
        "name": doc["doc_id"],
        "file": path.as_posix(),
        "mime_type": MIME[path.suffix],
        "group": doc["category"],
        "expected_type": "invoice",
        "expected_fields": {k: v for k, v in labelled.items() if v is not None},
        "absent_fields": [k for k, v in labelled.items() if v is None],
    }


def main() -> None:
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    manifest = requests.get(f"{BASE}/manifest.json", timeout=60)
    manifest.raise_for_status()
    documents = pick(manifest.json()["documents"])
    with ThreadPoolExecutor(max_workers=6) as pool:
        rows = list(pool.map(download, documents))
    LABELS.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    print(f"{len(rows)} invoices in {DOCS_DIR}, labels in {LABELS}")


if __name__ == "__main__":
    main()
