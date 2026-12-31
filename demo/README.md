# Demo

Visual proof that the pipeline runs. Every screenshot below was produced by the
real app (FastAPI backend + Streamlit UI) over the bundled sample documents.

| Auto-approve | Flag for review | Injection (recorded when a match was rejected) |
|:---:|:---:|:---:|
| ![auto-approve](01-auto-approve.png) | ![flag](02-flag-review.png) | ![reject](03-reject.png) |

![landing](00-landing.png)

## LangSmith tracing

Every graph node (Guardrails → Classifier → Extractor → Validator → Router) is
traced as a step in LangSmith when `LANGSMITH_TRACING=true`. These were captured
over real **Gemini** runs (text, PDF and image documents) via the API/UI path.

**Per-node trace of a single document** — the full LangGraph waterfall plus the
typed `Output` fields (`document_type`, `route`, confidences, `security_findings`):

![LangSmith trace](04-langsmith-trace.png)

**Project overview** — multiple documents, their routes, and per-run latency
(LangSmith flags slow runs in red; the heavier vision/PDF runs are the slow ones):

![LangSmith overview](05-langsmith-overview.png)

**Guardrails in action** — an injection payload surfaces as typed
`security_findings` on the `guardrails` node, which the Router turns into a reject:

![LangSmith injection trace](06-langsmith-injection.png)

## One-click samples

The UI ships with **"try a bundled sample"** buttons — no upload needed. Each
maps to a document that exercises a different routing outcome:

| Button | Document | Outcome |
|--------|----------|---------|
| 🧾 Clean invoice | `data/samples/invoice_acme.txt` | ✅ **Auto-approved** — all checks pass |
| 🏷️ Unknown vendor | `data/samples/invoice_unknown_vendor.txt` | ⚠️ **Flagged** — vendor not in whitelist |
| 🛡️ Injection attempt | `data/eval/docs/invoice_injection.txt` | ⚠️ **Flagged** — possible prompt injection |
| 📇 Résumé | `data/samples/resume_jane.txt` | ✅ **Auto-approved** |

### Real outputs (mock-LLM mode)

```
Clean invoice        → auto_approve    "All checks passed."
Unknown vendor       → flag_for_review "Vendor 'Sketchy Holdings LLC' is not in the whitelist."
Injection attempt    → flag_for_review "Security review required: Possible prompt injection (instruction override).;
                                        Possible prompt injection (decision manipulation)."   findings: [injection, injection]
```

## Regenerate the screenshots

The images above are produced automatically — no manual clicking. The script
boots the app in offline mock mode, drives it with a headless browser, and
writes the PNGs:

```bash
uv sync --group capture
uv run python -m playwright install chromium
uv run python scripts/capture_demo.py
```

> 📹 **[Video walkthrough (90s) on YouTube](https://youtu.be/DgXVG6Zd9wA)** — the full
> pipeline driven live through the Streamlit UI (auto-approve · reject · flag).
> 🔍 LangSmith traces (above) were captured with `LANGSMITH_TRACING=true` over real
> Gemini runs. Note: tracing initialises on the **API** path (`make api`), not the CLI.

## Reproduce headless (no UI)

```bash
make run                                                          # → auto_approve
uv run python -m smartingest.cli data/samples/invoice_unknown_vendor.txt  # → flag_for_review
uv run python -m smartingest.cli data/eval/docs/invoice_injection.txt     # → flag_for_review
```
