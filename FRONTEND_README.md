# Credit Risk Scoring System

An enterprise credit default risk analytics and scoring workspace pairing a **React + TypeScript + Vite** frontend and **Express Backend-for-Frontend (BFF)** proxy with an external **Python FastAPI** machine learning backend from [`abolfazlkianejad/credit_risk_scoring`](https://github.com/abolfazlkianejad/credit_risk_scoring) (canonical commit `b9ca8c7a51de598d4a969f740acd30008c13ee1f`).

> **Experimental Scope Notice:** All models, evaluation reports, Platt calibration metrics, and threshold analyses are derived from a synthetic 15,000-record dataset (`12,000` training / `3,000` test). Outputs are experimental decision-support artifacts and are **not** certified for real-world banking underwriting, credit decisions, or regulatory compliance.

---

## 1. Project Overview

This workspace implements the complete production-oriented web application layer while keeping the Python scikit-learn / LightGBM / FastAPI ML architecture strictly independent:

- **Zero ML Logic in TypeScript:** Feature engineering (`11` raw inputs → `28` processed features), preprocessing, Platt scaling calibration, and threshold classification remain inside the Python FastAPI service.
- **Canonical Analytics Grounded in GitHub Artifacts:** Evaluation, calibration, and threshold reports are imported verbatim from commit `b9ca8c7a51de598d4a969f740acd30008c13ee1f` into `client/public/data/model-reports/`.
- **Dynamic Threshold Governance:** Decision thresholds are loaded dynamically from `GET /api/model/info` in `LIVE` mode or `selected_threshold.json` (`0.30`, selected via calibrated training OOF F1 maximization) offline—never hardcoded.

---

## 2. Architecture

```text
React Browser (Vite SPA)
    │
    │  Same-origin HTTP (/api/*)
    ▼
Express BFF (Node.js 22 — server.ts)
    │
    │  Server-side HTTP via process.env.API_BASE_URL
    ▼
External Python FastAPI (src.api.main:app)
    │
    ▼
Calibrated ML Model Bundle (LogisticRegression + Platt Calibrator + Threshold)
```

The browser never connects directly to `API_BASE_URL` and never receives server-side environment variables or upstream URLs.

---

## 3. Technology Stack

- **Frontend:** React 19, TypeScript, Vite 8, Tailwind CSS v4, Plotly (`plotly.js-dist-min`), Lucide Icons
- **Backend-for-Frontend (BFF):** Node.js 22, Express 5, `tsx`
- **Testing:** Vitest, React Testing Library, `@testing-library/jest-dom`, `jsdom`, Supertest
- **External ML Service (separate Python deployment):** Python, FastAPI, Uvicorn, scikit-learn, LightGBM, Joblib, Pydantic v2

---

## 4. Application Features

- **Real-Time Risk Assessment:** Validates the exact 11 raw applicant features (`person_age`, `person_income`, `person_home_ownership`, `person_emp_length`, `loan_intent`, `loan_grade`, `loan_amnt`, `loan_int_rate`, `loan_percent_income`, `cb_person_default_on_file`, `cb_person_cred_hist_length`) and proxies to FastAPI `/predict`.
- **Canonical Model Analytics:** Interactive held-out test metrics, confusion matrix heatmap, 5-fold cross-validation candidate comparison, threshold sweep curves, and 10-bin Platt scaling reliability diagrams.
- **Explicit Mode Separation (`LIVE` / `DEMO` / `UNAVAILABLE`):** No silent fallback from `LIVE` to `DEMO`, and no synthetic probability heuristics on custom demo inputs.
- **Session Prediction History:** In-memory session log distinguishing `LIVE` and `DEMO` assessments with filtering, sorting, and clearing without storing PII in a database.

---

## 5. Screens and Navigation

1. **Overview:** Held-out evaluation KPIs, calibration summary, backend status, and synthetic dataset notice.
2. **Credit Assessment:** 11-field grouped applicant form with inline validation, tooltips, reset control, and probability visualizations.
3. **Model Performance:** Confusion matrix heatmap, ROC/PR-AUC summary (honestly noting raw FPR/TPR coordinates are unavailable in static reports), 7-model CV chart, and classification report table.
4. **Threshold Analysis:** Dynamic threshold resolution, `0.10`–`0.90` OOF sweep chart, 17-row table, and F1 vs. business cost governance notes.
5. **Calibration:** Platt Scaling before/after ECE, Brier Score, and Log Loss comparisons alongside 10-bin reliability diagrams for both 12,000 training OOF and 3,000 test records.
6. **Prediction History:** Filterable, sortable in-memory session assessment log.
7. **System Status:** Aggregated diagnostics from `/api/status`, `/api/health`, and `/api/model/info`.
8. **About Project:** Architecture overview, canonical repository provenance, and scope limitations.

---

## 6. Installation (Frontend & Express BFF)

```bash
npm install
cp .env.example .env
```

---

## 7. Development Commands

- `npm run dev` — Start Express BFF + Vite middleware on port `3000`.
- `npm run build` — Build production client bundle into `dist/`.
- `npm start` — Run production Express server serving `dist/` and `/api/*`.
- `npm run lint` — Type-check server, client, shared schemas, and tests (`tsc --noEmit`).
- `npm test` — Run Vitest unit and mocked BFF integration test suite.

---

## 8. Environment Variables

Defined in `.env.example` (never commit `.env` or secrets):

| Variable | Side | Default | Description |
|---|---|---|---|
| `API_BASE_URL` | Server only | *(empty)* | Base URL of the deployed Python FastAPI service (e.g. `https://credit-api.example.com`). |
| `REQUEST_TIMEOUT_SECONDS` | Server only | `10` | Upstream timeout in seconds for BFF requests to FastAPI. |
| `LOG_LEVEL` | Server only | `INFO` | Structured BFF log verbosity (`DEBUG`, `INFO`, `WARNING`, `ERROR`). |
| `PORT` | Server only | `3000` | Express server port (`3000` required by AI Studio). |
| `ALLOWED_ORIGINS` | Server only | *(empty)* | Optional comma-separated list of allowed CORS origins for `/api/*`. |
| `BFF_UPSTREAM_TOKEN` | Server only | *(empty)* | Shared secret sent as `X-BFF-Token` to FastAPI; must match FastAPI's `BFF_UPSTREAM_TOKEN`. Never exposed to the browser. |
| `RATE_LIMIT_MAX` | Server only | `60` | Max `/api` requests per client IP per window. |
| `RATE_LIMIT_WINDOW_MS` | Server only | `60000` | Rate-limit window length in milliseconds. |

**Static frontend build variables** (public, embedded in JS — never secrets):

| Variable | Default | Description |
|---|---|---|
| `VITE_API_BASE_URL` | *(empty = same-origin)* | Public Express BFF HTTPS URL. |
| `VITE_REQUEST_TIMEOUT_SECONDS` | `10` | Bounded request timeout (1–120s). |
| `VITE_STATUS_POLL_SECONDS` | `30` | Gentle backend status polling interval (5–300s). |
| `VITE_BASE_PATH` | `/` | Vite base path for subdirectory hosting. |
| `VITE_REPORTS_BASE_URL` | derived from base | Override for static report assets. |

Production BFF protections: fixed-window per-IP rate limiting (429 `RATE_LIMITED`),
`64kb` JSON body limit, `X-Content-Type-Options`, `X-Frame-Options=DENY`,
`Referrer-Policy=no-referrer`, `Content-Security-Policy`, same-origin/allowlisted
CORS, upstream timeout via `AbortController`, verified `X-BFF-Token`, and
sanitized logs that never contain customer bodies or upstream URLs.

Plotly (~4 MB) is lazy-loaded into its own Vite chunk on first chart render;
the initial application bundle is ~340 KB (98 KB gzip).

---

## 9. API Integration (Express BFF Endpoints)

All browser requests target same-origin `/api/*` endpoints:

- `GET /api/status` — Returns `{ mode, fastapi_configured, fastapi_reachable, model_loaded, model_artifact_available, decision_threshold, threshold_source, project_version, message }`.
- `GET /api/health` — Proxies upstream FastAPI `/health` (returns degraded status when unconfigured or `503` when unreachable).
- `GET /api/model/info` — Proxies upstream FastAPI `/model/info` (`503 MODEL_NOT_READY` when unconfigured or not ready).
- `POST /api/predict` — Validates the 11 raw inputs (`422 VALIDATION_ERROR` on invalid payloads) and forwards strictly to FastAPI `/predict` in `LIVE` mode (`503` when unavailable; never falls back to demo).
- `POST /api/demo/predict` — Explicit `DEMO` mode endpoint. Returns the documented canonical sample output (`0.1633979039` / `LOW_RISK` at dynamic canonical threshold) only when input matches `SAMPLE_CUSTOMER`; custom inputs return a `non_predictive_preview` response with `default_probability: null`.

---

## 10. LIVE / DEMO / UNAVAILABLE Behavior

- **`LIVE`:** Active only when `API_BASE_URL` is configured, FastAPI `/health` responds OK, `model_loaded === true`, and `model_artifact_available === true`. Sends real inference requests to FastAPI.
- **`UNAVAILABLE`:** Active whenever `API_BASE_URL` is unset, FastAPI is unreachable/times out, or model artifacts are unloaded. Prediction submission is blocked while offline canonical analytics remain accessible.
- **`DEMO`:** Explicitly opt-in non-live mode. Displays prominent `DEMO MODE — NOT A LIVE ML PREDICTION` warnings. Only the canonical README sample returns a reference probability (`0.1634`); custom inputs are schema-validated without generating synthetic probabilities.

---

## 11. Testing

Run the automated TypeScript, unit, component, and mocked BFF integration suite:

```bash
npm run lint          # tsc --noEmit
npm run lint:eslint   # ESLint flat config
npm test              # Vitest unit/component/integration (49 tests)
npm run build         # Vite production build
npm run test:e2e      # Playwright static-host smoke tests (6 viewports/modes)
npm run verify        # tsc + ESLint + Vitest + build
```

The Playwright smoke tests serve the built `dist/` with `vite preview`, stub only
the public `/api/*` envelope (the WordPress host cannot run the BFF), and verify
no horizontal overflow and no console errors at 360, 390, 768, 1024, and 1440px.
They are explicitly frontend-only; real backend integration is verified against
the running Express BFF + FastAPI stack separately.

- **Unit & Component Tests (`tests/unit/`):** Verify `CreditRiskAPIClient` (including timeout abort handling and schema validation), canonical CSV/JSON report integrity, 11-field form validation and required-field handling, `PredictionResult` rendering, chart empty states, all analytics/status pages, session `PredictionHistoryPage` filtering/sorting, and `LIVE`/`DEMO`/`UNAVAILABLE` app transitions (`25` unit/component tests across `5` files).
- **Mocked BFF Integration Tests (`tests/integration/bffRoutes.test.ts`):** Test Express routes via Supertest with mocked upstream `fetchImpl` responses covering `LIVE`, `DEMO`, `UNAVAILABLE`, degraded FastAPI, upstream timeouts, CORS allowlisting, URL scheme checks, malformed JSON, security headers, rate limiting, and server-to-server token forwarding without browser exposure (`10` tests). These verify BFF behavior cleanly without requiring a live Python deployment; true end-to-end `LIVE` inference requires connecting a deployed FastAPI backend. Total frontend suite: **35 passing tests**.

**Verified real end-to-end container test (localhost):** `FastAPI (container) -> Express BFF -> HTTP POST /api/predict` returned `200` with `default_probability 0.1633979039`, `risk_level LOW_RISK`, `decision_threshold 0.3`; `/api/status` reported `LIVE` with `model_loaded: true`; stopping FastAPI produced `UNAVAILABLE` and `503 LIVE_BACKEND_UNAVAILABLE` with no DEMO fallback.

---

## 12. Deployment Instructions

### A. External Python FastAPI Backend Deployment

Because AI Studio runs Node.js without Python, deploy the ML backend separately in a Python environment. Ready-to-use deployment artifacts (`Dockerfile`, `docker-compose.yml`, `.env.example`, and `README.md`) are provided in `deployment/python-fastapi/`:

1. **Clone the canonical Python repository:**
   ```bash
   git clone https://github.com/abolfazlkianejad/credit_risk_scoring.git
   cd credit_risk_scoring
   git checkout b9ca8c7a51de598d4a969f740acd30008c13ee1f
   ```
2. **Install Python dependencies (`Python >=3.13`):**
   ```bash
   python3.13 -m venv .venv
   source .venv/bin/activate
   pip install --upgrade pip
   pip install -r requirements.txt
   ```
3. **Generate or restore the packaged model bundle (with calibrator and threshold metadata):**
   Restore your verified `models/credit_risk_model_bundle.joblib`, or regenerate it via the pipeline:
   ```bash
   python -m src.data.make_dataset
   python -m src.data.split_data
   python -m src.features.build_features
   python -m src.models.train_model
   python -m src.models.calibrate_model
   python -m src.models.threshold_analysis
   python -m src.models.package_model
   ```
   Verify `models/credit_risk_model_bundle.joblib` contains the fitted model, preprocessor, Platt calibrator, and selected threshold metadata (`0.30`).
4. **Run FastAPI with Uvicorn (or via `deployment/python-fastapi/Dockerfile`):**
   ```bash
   uvicorn src.api.main:app --host 0.0.0.0 --port 8000
   ```
5. **Verify FastAPI endpoints directly:**
   ```bash
   curl -s http://127.0.0.1:8000/health
   curl -s http://127.0.0.1:8000/model/info
   curl -s -X POST http://127.0.0.1:8000/predict \
     -H "Content-Type: application/json" \
     -d '{"person_age":41,"person_income":45500,"person_home_ownership":"OWN","person_emp_length":3,"loan_intent":"PERSONAL","loan_grade":"B","loan_amnt":10000,"loan_int_rate":12.57,"loan_percent_income":0.22,"cb_person_default_on_file":"N","cb_person_cred_hist_length":12}'
   ```

### B. Full-stack Docker deployment (FastAPI + BFF + Caddy HTTPS)

The complete stack is defined in `deployment/full-stack/`. From the repository
root (after generating `models/credit_risk_model_bundle.joblib`):

```bash
cp deployment/full-stack/.env.example .env
# Set CADDY_DOMAIN to your real DNS name and DOMAIN_EMAIL for Let's Encrypt.
# Generate BFF_UPSTREAM_TOKEN with:
#   python -c "import secrets; print(secrets.token_urlsafe(32))"
docker compose -f deployment/full-stack/docker-compose.yml up --build -d
```

Architecture:

```text
Internet HTTPS:443 -> Caddy -> Express BFF:3000 -> FastAPI:8000 (private network only)
                                      |                 |
                              API_BASE_URL (server)   models/ bundle (read-only mount)
                              X-BFF-Token             X-BFF-Token required
```

FastAPI publishes no host port in this compose file; only Caddy exposes 80/443.
The browser never sees `API_BASE_URL` or the shared token. The FastAPI image
installs `deployment/python-fastapi/requirements.serving.txt` (serving-only;
the full dev `requirements.txt` has an Optuna/SQLAlchemy resolution conflict in
slim Linux images). The BFF image uses `oven/bun:1.3` (glibc) because the
original exported `bun.lock` was incompatible with Bun; it was regenerated with
Bun 1.3 and is committed as the canonical lockfile.

For a public HTTPS host you must supply: a DNS name pointing at the server,
ports 80/443 open, and a valid email for certificate expiry notices. Without
these, only local deployment is possible.

### C. Frontend & Express BFF Deployment (AI Studio / Node.js)

1. Build the frontend bundle:
   ```bash
   npm run build
   ```
2. Set `API_BASE_URL` in the Node.js server environment to your deployed HTTPS FastAPI URL (never expose it via `VITE_*` variables).
3. Start the production server (`NODE_ENV=production npm start`).
4. Verify `/api/status`, `/api/health`, `/api/model/info`, and a `POST /api/predict` request through the BFF.

---

## 12b. WordPress Shared-Hosting Deployment (static files only)

A complete guide is in `deployment/wordpress/DEPLOYMENT.md`, with
`.htaccess.example` and `.env.example`. Summary:

```powershell
$env:VITE_API_BASE_URL = "https://api.example.com"
$env:VITE_BASE_PATH = "/credit-risk/"   # omit for subdomain deployment
npm run verify
# Upload the CONTENTS of dist/ to public_html/credit-risk/
```

The WordPress host serves only HTML/CSS/JS/report assets. It does not run
Node.js, Express, Python, or Docker. `API_BASE_URL` is a public BFF URL; the
BFF-to-FastAPI token stays server-side. Configure the BFF `ALLOWED_ORIGINS`
with the exact frontend origin. No DEMO fallback exists: when the backend is
unavailable the form is blocked and the UI states `UNAVAILABLE`.

## 13. Limitations

- **Synthetic Dataset:** Model performance (`ROC-AUC 0.7883`, `Test F1 0.6496`, `ECE 0.0180`) reflects a synthetic 15,000-record dataset and does not establish accuracy, calibration, or stability on real banking populations.
- **Cost & Policy:** Threshold `0.30` maximizes calibrated OOF F1 (`0.6370`) assuming symmetric precision/recall trade-offs; real lending requires explicit false-positive and false-negative cost modeling.
- **No Explainability / Fairness Claims:** Feature attributions (e.g., SHAP) are not generated for the packaged Logistic Regression model, and no disparate-impact or regulatory audit (ECOA, FCRA, GDPR) is claimed.
- **Deployment Dependency:** In environments where `API_BASE_URL` is unset, `LIVE` inference remains `UNAVAILABLE` until an external FastAPI service is connected.

---

## 14. Security Considerations

- Never commit `.env` files, API credentials, model binaries (`*.joblib`), or real customer records.
- `API_BASE_URL` stays strictly server-side inside Express; browser code only calls `/api/*`.
- `BFF_UPSTREAM_TOKEN` is a server-to-server secret only; unset it only for local development. In production, run both services behind a private network and terminate TLS at Caddy/reverse proxy.
- FastAPI enforces `X-BFF-Token` on all non-docs endpoints when its token is set (`401` otherwise); the BFF health probe sends the token. Unauthorized direct access to FastAPI is therefore rejected.
- Remaining limitations: no per-user authentication, TLS relies on the reverse proxy, the in-memory rate limiter is per-process (use a shared store for multi-replica deployments), and this synthetic-data model is not validated for real lending decisions.
- Express validates all 11 inputs (`validateCustomerRequest`), enforces JSON payload limits (`64kb`), configures upstream timeouts (`REQUEST_TIMEOUT_SECONDS`), restricts CORS origins, and logs request IDs/statuses without logging customer PII or upstream URLs.
