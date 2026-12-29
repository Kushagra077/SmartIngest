# Eval data

| File | Documents | Runs in CI |
|---|---|---|
| `golden.jsonl` | 5 text files written for this repo | yes, on the mock model |
| `multimodal.jsonl` | 1 PDF and 1 PNG made by `scripts/make_sample_docs.py` | no |
| `public_invoices.jsonl` | 60 public invoices, downloaded by `scripts/fetch_public_invoices.py` | no |

The labels in `public_invoices.jsonl` and the documents they describe come from
[Invoice Extraction Benchmark v1](https://huggingface.co/datasets/drew-ipp/invoice-extraction-benchmark)
by InvoiceParser Pro (2026), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Changes: a 60-document sample, with the labels renamed to this project's fields. The
invoices are synthetic; no real company or customer appears in them.
