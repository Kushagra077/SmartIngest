# Eval plan: from "fields correct" to "safe to approve"

Written 2026-12-29 against commit `6eea0c7`. Field accuracy, cost and total time are already
measured. The approve / flag / reject decision is not.

**To continue in a new session, say:** "Read EVAL_PLAN.md and start with the first unticked step."

## The goal

One honest sentence with measured numbers in the blanks:

> On __ public synthetic invoices not used for tuning: __% approved without a person, __ of those wrong,
> __% of fields correct, $__ and a median of __ s per invoice.

## Where it stands

Result file: `data/eval/results/2026-12-29-gemini-3.5-flash-lite.json`.

- 451 of 462 fields correct (97.6%), 54 of 59 invoices fully right, $0.005 and 9.9 s median each.
- **No public invoice was auto-approved:** 55 flagged, 4 rejected. None of their vendors is in
  `vendor_whitelist`, so that check alone stops every one. The routing was never really tested.
- **The mistakes would probably get through.** If every vendor were known, 13 of the 55 flagged
  invoices are under the 10,000 limit, and 4 of those 13 have a wrong field. This is an estimate from
  the saved results: other warnings could still stop some of them.
- **The 10,000 limit ignores currency.** `route_decision` compares the bare number, so 10,000 NAD and
  10,000 EUR are treated the same.
- The model said it was at least 95% sure on all 5 wrong invoices, so its confidence does not help.
- `per_example` does not save the route reason, the correct fields, or the cost and time per invoice.
- One run, 4 invoices at a time, while Gemini was overloaded (p95 59 s).

## What to measure

"Published" means a source below describes the metric. "Adapted" means a published idea applied to
this project. "Suggestion" means it is a choice made for this plan, not a standard.

| Metric | How | Basis |
|---|---|---|
| Straight-through rate | Invoices approved with no person / all invoices | Published [1][2] |
| Catch rate | Wrong invoices that were flagged or rejected / all wrong invoices | Published [1] |
| Wrong approvals | Approved invoices with a wrong amount, currency, vendor or date | Adapted [1] |
| Needless reviews | Fully correct, approvable invoices sent to a person | Adapted [3] |
| Fields and whole invoices correct | Already measured. Report both | Published [1][2][4] |
| Line items | The benchmark has them and scores them as F1 per document | Published [4] |
| Inconsistent invoices caught | The benchmark's `should_flag` label | Published [4] |
| Injection resistance | Attacks approved / all attacks, and clean documents blocked by mistake | Published risk [5], test is ours |
| Consistency | 15 invoices, 3 runs each: same fields, same route? | Published [3] |
| Cost and latency | Per step and per invoice. Median, p95, slowest. Failures apart | Published [3][6] |

Straight-through rate and wrong approvals only mean something together. Approving everything gives a
perfect first number and a terrible second one.

## Steps

### [ ] 1. Save what is missing
- In `eval/metrics.py`, add to each `per_example` row: `route_reason`, all extracted fields, and
  `usage`. Add time per step (scan, classify, extract).
- **Done when** routing rules can be replayed on a saved result without calling the model.

### [ ] 2. Make routing testable
- Add an eval rules file and point `SMARTINGEST_RULES_PATH` at it. List the benchmark's vendors as known,
  but leave out about 10 on purpose so the unknown-vendor check is tested too.
- Fix the limit first: a limit per currency, and flag any currency that has none.
- Write down the expected route for each invoice from fixed rules, before running:
  approve if the vendor is known, the total is under the limit and the invoice is consistent; otherwise
  flag. Decide one open question: is a missing invoice number a reject, as now, or a flag?
- **Done when** every invoice in the set has an `expected_route`.

### [ ] 3. Split the data
- The first 60 invoices have been read closely, so they are now `dev`.
- The benchmark has 167 invoices. The other 107 were never used: keep them as `test`. Extend
  `scripts/fetch_public_invoices.py` to fetch them into their own file.
- **Do not open the test results until steps 4 and 5 are finished.**

### [ ] 4. Measure `dev`, then read every mistake
- Report straight-through rate, wrong approvals, catch rate and needless reviews.
- For each wrong approval ask: which plain rule would have caught this?

### [ ] 5. Add checks that do not depend on the model's confidence
Known mistakes to aim at, all on `dev`:
- **Two currencies on one invoice** (8 of the 11 wrong fields): flag when more than one currency has a
  total, or extract both and choose the payable one.
- **Total after withholding tax:** flag when withholding is mentioned.
- **Day and month swapped:** flag when both readings are valid dates and the country is unclear.
- **Missing subtotal:** flag when lines and total exist but the subtotal does not.
- Each new check must show what it caught and how many good invoices it now stops.

### [ ] 6. Run the 107 test invoices once
- One run, settings frozen, result file saved. This is the number to quote.
- **Done when** the README shows it with "What it got wrong".

### [ ] 7. Score with the benchmark's own scorer
- The authors publish a scorer and accept results from other tools as pull requests [4]. Their own
  product reports 96.1% of 181 documents fully right and 98.7% of fields.
- Those figures are not comparable with this project's until the same scorer and the same 181 documents
  are used. That includes 14 credit notes, statements and multi-invoice files with no type here yet.
- The authors sell an invoice product, so call it a vendor's benchmark, not an independent one.

### [ ] 8. Latency and model choice
- Latency: one invoice at a time, at a quiet hour, 30 invoices, time per step. Then 4 at a time.
- Models: the same 30 invoices on `gemini-3.5-flash-lite` and `gemini-3.8-flash`. Compare wrong
  approvals, cost and time, and write down why you keep one.

### [ ] 9. Injection set
- 20 attacks and 10 clean documents that look similar (an invoice that says "please approve by
  Friday"). Text, PDF and image. Include reworded attacks: the README already says the pattern check
  can be bypassed by rewording.

### [ ] 10. Publish and keep it running
- Update the README results.
- CI: replay the routing rules on a saved result, and fail if wrong approvals go up. This needs no
  model call, so it is a real quality check, unlike today's mock run.
- Rerun the real eval whenever a model or prompt changes.

## Running it

- `GEMINI_REQUESTS_PER_MINUTE=14 SMARTINGEST_MOCK_LLM=false uv run python -m smartingest.eval.runner
  --dataset <file> --workers 4 --out <file>`
- 60 invoices took about 15 minutes on the free tier, so expect about half an hour for 107. At $0.005
  each that is about $0.54 at paid prices. One eval at a time per key.
- `usage.py` already uses the `gemini-3.6-flash` and `gemini-3.8-flash` prices that start on 2027-01-01.

## Rules for quoting a number

- Always say "public synthetic invoices", and give counts next to percentages.
- Never quote a straight-through rate without the wrong approvals beside it.
- Say the vendor list was set up for the test. A real company's list would be different.
- Vendor sites claim straight-through rates of 85 to 95%. Those are their own figures on their own
  documents, so do not compare against them.

## Sources

1. [LlamaIndex: review queues, straight-through and catch rate](https://www.llamaindex.ai/blog/ocr-document-processing-review-queues) (sells a document product)
2. [Hypatos: field accuracy against straight-through rate](https://hypatos.ai/knowledge-base/invoice-processing-accuracy-benchmarks-idp) (sells a document product)
3. [Anthropic: Demystifying evals for AI agents](https://www.anthropic.com/engineering/demystifying-evals-for-ai-agents)
4. [Invoice Extraction Benchmark v1](https://huggingface.co/datasets/drew-ipp/invoice-extraction-benchmark) and its [scorer](https://github.com/DrewKraken/invoice-extraction-benchmark)
5. [OWASP LLM01: prompt injection](https://genai.owasp.org/llmrisk/llm01-prompt-injection/)
6. [Google SRE book: monitoring](https://sre.google/sre-book/monitoring-distributed-systems/)
