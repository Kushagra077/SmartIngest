# Deploying SmartIngest

SmartIngest runs as **two processes** — the FastAPI backend and the Streamlit
UI that talks to it. This guide covers running both with Docker locally and
hosting them on a PaaS. A `Dockerfile` and `docker-compose.yml` are included; no
host is wired up for you, so you stay in control of accounts and secrets.

---

## 1. Local — Docker Compose (recommended first run)

```bash
cp .env.example .env        # then edit: add GEMINI_API_KEY, or keep mock mode
docker compose up --build
```

- UI  → http://localhost:8501
- API → http://localhost:8000  (OpenAPI docs at `/docs`)

The `ui` service waits for the `api` healthcheck and reaches it by service name
(`SMARTINGEST_API_URL=http://api:8000`). Uploaded files and the SQLite job DB
persist in the `smartingest-data` named volume.

To run the public-facing demo against real Gemini, set in `.env`:

```ini
SMARTINGEST_MOCK_LLM=false
GEMINI_API_KEY=your-key
GEMINI_MODEL=gemini-3.5-flash-lite
GEMINI_MODEL_FALLBACKS=gemini-3.8-flash,gemini-3.6-flash
```

---

## 2. Required configuration / secrets

| Variable | Required? | Notes |
|----------|-----------|-------|
| `GEMINI_API_KEY` | Real-LLM mode only | Set as a **secret**, never commit it. |
| `SMARTINGEST_MOCK_LLM` | — | `true` runs offline (no key, no cost). |
| `GEMINI_MODEL` / `GEMINI_MODEL_FALLBACKS` | — | Primary + ordered backups; auto-failover on retired, rate-limited, overloaded or slow models. |
| `GEMINI_TIMEOUT_SECONDS` | — | Per-model request limit (default 60, minimum 10). |
| `SMARTINGEST_RATE_LIMIT_PER_MINUTE` | — | Per-IP cap (default 10). |
| `SMARTINGEST_RATE_LIMIT_PER_DAY` | — | **Global** daily cap that protects the free tier (default 200). |
| `SMARTINGEST_API_URL` | UI only | Public URL of the API service (see below). |
| `SMARTINGEST_API_KEY` | Public deployments | Same value on both services; the API then refuses requests without it. |
| `SMARTINGEST_RETENTION_MINUTES` | — | Delete finished jobs and files after this long (default 0, keep). |
| `GEMINI_REQUESTS_PER_MINUTE` | — | Space out model calls to stay under a quota (default 0, off). |

> **Spend guard:** on a public demo, keep `SMARTINGEST_RATE_LIMIT_PER_DAY`
> conservative. It caps total uploads/day across *all* visitors, so the Gemini
> quota can't be drained by the link being shared.

---

## 3. Render (free, two services)

[`render.yaml`](render.yaml) describes both services, so there is nothing to fill in by
hand except the Gemini key:

1. Push the repo to GitHub.
2. In Render: **New > Blueprint**, pick the repo, and paste `GEMINI_API_KEY` when asked.
3. Open the `smartingest-ui` URL.

What the blueprint sets for a public demo:

| Setting | Value | Why |
|---|---|---|
| `SMARTINGEST_API_KEY` | generated, shared by both services | only the UI can use the API |
| `SMARTINGEST_RATE_LIMIT_PER_DAY` | 50 uploads | protects the Gemini quota |
| `GEMINI_REQUESTS_PER_MINUTE` | 14 | the free tier of 3.5 Flash-Lite allows 15 |
| `SMARTINGEST_RETENTION_MINUTES` | 30 | uploads and results are deleted |
| `SMARTINGEST_DEMO` | `true` | asks visitors not to upload confidential files |

Free services sleep after 15 idle minutes. The first visit then takes a minute or two, and
jobs and the daily count start over, because the free disk is not kept.

Railway works too: create the same two services from the `Dockerfile` with the commands and
variables in `render.yaml`.

---

## 4. Streamlit Community Cloud (frontend only)

Streamlit Cloud runs a single Python app, so it can host **only the UI**. Deploy
the API elsewhere (section 3), then on Streamlit Cloud:

- App file: `src/frontend/streamlit_app.py`
- Secret: `SMARTINGEST_API_URL = "https://<your-api-host>"`

`requirements.txt` installs the `smartingest` package itself (its last line is
`.`), so the UI's `from smartingest...` imports resolve in Streamlit Cloud's
pip-based environment.

(If you later want a single free deploy with no separate backend, the UI can be
refactored to call the pipeline in-process — ask and I'll wire it up.)

---

## 5. Publish to Docker Hub

`.github/workflows/publish.yml` runs the offline stack on a scanned invoice, then pushes two images for
Intel and ARM: `smartingest:latest` (Gemini) and `smartingest:latest-offline` (with OCR; the model is
downloaded on first start, not included).

1. On Docker Hub, create an access token with read and write access.
2. In the GitHub repo, under Settings > Secrets and variables > Actions, add `DOCKERHUB_USERNAME` and
   `DOCKERHUB_TOKEN`.
3. Push a version tag (`git tag v0.1.0 && git push origin v0.1.0`), or run "Publish images" by hand.

To use the published image: `SMARTINGEST_IMAGE=<user>/smartingest:latest-offline docker compose -f
docker-compose.offline.yml up --no-build`.

---

## 6. Pre-deploy checklist

```bash
make test                                        # all offline
uv run python -m smartingest.eval.runner --mock  # eval gate, no API spend
docker compose up --build                        # smoke-test both services
```

Then confirm: `GEMINI_API_KEY` is set as a secret (not in the image), the daily
rate cap is sane, and the UI's `SMARTINGEST_API_URL` points at the deployed API.
