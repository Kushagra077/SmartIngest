"""Download the public invoice eval set and write its labels.

The 167 synthetic invoices (PDFs, scans, phone photos, handwriting) of the "Invoice
Extraction Benchmark v1" by InvoiceParser Pro, CC BY 4.0:
https://huggingface.co/datasets/drew-ipp/invoice-extraction-benchmark

The revision is pinned and every file is checked against the published hash. They
are split in two:

* dev, 60 invoices: used to find mistakes and tune checks. Fixed by a rule (see
  ``pick``), not by hand.
* test, the other 107: run once, after tuning is finished.

The benchmark's 14 other documents (credit notes, statements, files holding
several invoices) are saved too. SmartIngest has no type for them, so the only
right answer is not to approve one.

It also writes the rules the eval runs with (``config/rules.yaml`` with the
benchmark's vendors as known) and each invoice's expected route, which comes from
the labels alone (see ``expected_route``), never from a run.

    uv run python scripts/fetch_public_invoices.py
"""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
import yaml

REVISION = "446bab08662790cb39457792243bff5704373b95"
BASE = (
    "https://huggingface.co/datasets/drew-ipp/invoice-extraction-benchmark"
    f"/resolve/{REVISION}/corpus/v1"
)
EVAL_DIR = Path("data/eval")
DOCS_DIR = EVAL_DIR / "public"  # not in git
DEV_LABELS = EVAL_DIR / "public_invoices.jsonl"
TEST_LABELS = EVAL_DIR / "public_invoices_test.jsonl"
OTHER_LABELS = EVAL_DIR / "public_other.jsonl"
BASE_RULES = Path("config/rules.yaml")
EVAL_RULES = EVAL_DIR / "rules.yaml"
HELD_OUT_VENDORS = 10  # left off the known list, to test the unknown-vendor check

# Documents per category in dev.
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


def held_out(vendors: set[str]) -> set[str]:
    """Vendors to treat as unknown: the first few in hash order."""
    ordered = sorted(vendors, key=lambda v: hashlib.sha256(v.encode()).hexdigest())
    return set(ordered[:HELD_OUT_VENDORS])


def expected_route(key: dict, known: set[str], limits: dict[str, float]) -> str:
    """Approve a complete, consistent invoice from a known vendor within its limit."""
    approve = (
        key["vendor_name"] in known
        and bool(key["invoice_number"])
        and bool(key["invoice_date"])
        and key["total"] is not None
        and not key["should_flag"]
        and key["currency"] in limits
        and key["total"] <= limits[key["currency"]]
    )
    return "auto_approve" if approve else "flag_for_review"


def fetch(doc: dict) -> Path:
    """Save one document, unless it is already there, and check its hash."""
    path = DOCS_DIR / Path(doc["file"]).name
    if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest() != doc["sha256"]:
        response = requests.get(f"{BASE}/{doc['file']}", timeout=60)
        response.raise_for_status()
        if hashlib.sha256(response.content).hexdigest() != doc["sha256"]:
            raise SystemExit(f"Hash mismatch for {doc['file']}")
        path.write_bytes(response.content)
    return path


def download_other(doc: dict) -> dict:
    """Label a document that is not a single invoice: it must not be approved."""
    path = fetch(doc)
    return {
        "name": doc["doc_id"],
        "file": path.as_posix(),
        "mime_type": MIME[path.suffix],
        "group": doc["kind"],
        "expected_type": "unknown",
        "expected_fields": {},
        "expected_route": "flag_for_review",
    }


def download(doc: dict, known: set[str], limits: dict[str, float]) -> dict:
    """Save one invoice and return its label line."""
    path = fetch(doc)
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
        "expected_route": expected_route(key, known, limits),
    }


def main() -> None:
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    manifest = requests.get(f"{BASE}/manifest.json", timeout=60)
    manifest.raise_for_status()
    documents = manifest.json()["documents"]

    # Known vendors come from every invoice, so later samples are covered too.
    vendors = {d["expected"]["vendor_name"] for d in documents if d["kind"] == "invoice"}
    known = vendors - held_out(vendors)
    rules = yaml.safe_load(BASE_RULES.read_text(encoding="utf-8"))
    rules["vendor_whitelist"] = sorted(known)
    EVAL_RULES.write_text(
        "# Written by scripts/fetch_public_invoices.py: config/rules.yaml with the\n"
        "# benchmark's vendors as known. Do not edit; run the script again.\n"
        + yaml.safe_dump(rules, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    limits = rules["thresholds"]["invoice_auto_approve_max_amount"]

    dev = pick(documents)
    in_dev = {d["doc_id"] for d in dev}
    test = [d for d in documents if d["kind"] == "invoice" and d["doc_id"] not in in_dev]

    with ThreadPoolExecutor(max_workers=6) as pool:
        for labels, split in ((DEV_LABELS, dev), (TEST_LABELS, test)):
            rows = list(pool.map(lambda d: download(d, known, limits), split))
            labels.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            print(f"{len(rows)} invoices in {DOCS_DIR}, labels in {labels}")
        other = [d for d in documents if d["kind"] != "invoice"]
        rows = list(pool.map(download_other, other))
        OTHER_LABELS.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        print(f"{len(rows)} other documents in {DOCS_DIR}, labels in {OTHER_LABELS}")


if __name__ == "__main__":
    main()
