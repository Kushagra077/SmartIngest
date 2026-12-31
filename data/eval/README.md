# Eval data

| File | Documents | Runs in CI |
|---|---|---|
| `golden.jsonl` | 5 text files written for this repo | yes, on the mock model |
| `multimodal.jsonl` | 1 PDF and 1 PNG made by `scripts/make_sample_docs.py` | no |
| `public_invoices.jsonl` | `dev`: 60 public invoices, used to find mistakes and tune checks | no |
| `public_invoices_test.jsonl` | `test`: the other 107, run once after tuning is finished | no |
| `public_other.jsonl` | the benchmark's 14 credit notes, statements and multi-invoice files | no |

`scripts/fetch_public_invoices.py` downloads all 181 public documents and writes their labels.
`results/benchmark/` holds the predictions and scores from the benchmark authors' own scorer
(commit `835afa0`), made with `scripts/export_benchmark_predictions.py`.

Both public files give each invoice's expected route, taken from the labels. Run them with
`SMARTINGEST_RULES_PATH=data/eval/rules.yaml`, which treats 88 of the benchmark's 98 vendors as known.

To try other routing rules on a saved result without calling the model:
`uv run python -m smartingest.eval.replay data/eval/results/<file>.json`. Results saved before
2026-12-30 do not hold the inputs for this.

The labels in the two public files and the documents they describe come from
[Invoice Extraction Benchmark v1](https://huggingface.co/datasets/drew-ipp/invoice-extraction-benchmark)
by InvoiceParser Pro (2026), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Changes: the 167 invoices split in two, with the labels renamed to this project's fields, expected
routes and a known-vendor list added, and the 14 other documents labelled as not to be approved. The invoices are synthetic; no real company or
customer appears in them.
