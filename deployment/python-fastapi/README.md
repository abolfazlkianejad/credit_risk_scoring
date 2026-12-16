# External Python FastAPI Deployment Package

This directory contains the external deployment artifacts and verification runbook for the canonical Python ML backend:

- **Repository:** `https://github.com/abolfazlkianejad/credit_risk_scoring`
- **Verified Commit:** `b9ca8c7a51de598d4a969f740acd30008c13ee1f` (`main`)
- **Required Python:** `>=3.13` (`pyproject.toml`)
- **Framework:** FastAPI + Uvicorn + scikit-learn + LightGBM + Joblib + Pydantic v2

> Note: Model binaries (`models/*.joblib`) are intentionally excluded from GitHub. You must generate or restore `models/credit_risk_model_bundle.joblib` before the FastAPI service can transition from `degraded` to `healthy` (`LIVE` mode).

---

## 1. Required Artifacts & Generation Pipeline

The FastAPI service (`src/api/dependencies.py`) loads one packaged runtime bundle at startup:

- `models/credit_risk_model_bundle.joblib`

That bundle is produced by `python -m src.models.package_model` from:
1. `models/logistic_regression_baseline.joblib` (fitted Logistic Regression model)
2. `models/preprocessor.joblib` (fitted 28-feature preprocessing pipeline)
3. `models/probability_calibrator.joblib` (Platt scaling calibrator fitted on 12,000 training OOF samples)
4. `reports/metrics/selected_threshold.json` (`selected_threshold: 0.30` via calibrated training OOF F1 maximization)

### Generate Artifacts Locally from Canonical Commit

```bash
git clone https://github.com/abolfazlkianejad/credit_risk_scoring.git
cd credit_risk_scoring
git checkout b9ca8c7a51de598d4a969f740acd30008c13ee1f

python3.13 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

# Execute data, feature, training, calibration, threshold, and packaging stages:
python -m src.data.make_dataset
python -m src.data.split_data
python -m src.features.build_features
python -m src.models.train_model
python -m src.models.calibrate_model
python -m src.models.threshold_analysis
python -m src.models.package_model
```

Verify `models/credit_risk_model_bundle.joblib` now exists.

---

## 2. Container Deployment (Docker / Cloud Run / VPS)

Copy `Dockerfile`, `docker-compose.yml`, and `.env.example` from this folder into the root of your cloned `credit_risk_scoring` repository:

```bash
# From the repository root (src/, models/, requirements.txt live there):
cp deployment/python-fastapi/.env.example .env
docker compose -f deployment/python-fastapi/docker-compose.yml up --build -d
```

Or build and run directly with Docker:

```bash
docker build -t credit-risk-fastapi:0.1.0 .
docker run -d \
  --name credit-risk-fastapi \
  -p 8000:8000 \
  -e LOG_LEVEL=INFO \
  -v "$(pwd)/models:/app/models:ro" \
  credit-risk-fastapi:0.1.0
```

### Direct Uvicorn Command (Without Docker)

```bash
uvicorn src.api.main:app --host 0.0.0.0 --port 8000
```

---

## 3. Health Check & Model Readiness Behavior

- **Startup Without Bundle:** FastAPI starts cleanly in degraded mode without crashing.
- **Server-to-server auth:** set `BFF_UPSTREAM_TOKEN` on both FastAPI and the BFF to require `X-BFF-Token` on non-docs endpoints (HTTP `401` otherwise). The BFF reads it only from its server environment; it is never sent to the browser. Leave unset for local development.
- **`GET /health`:** Returns HTTP `200` when healthy (and when degraded, by design — inspect `model_loaded`).
  - When `models/credit_risk_model_bundle.joblib` is loaded:
    `{"status":"healthy","api_status":"available","model_loaded":true,"model_artifact_available":true,"project_version":"0.1.0"}`
  - When bundle is missing or failed to load:
    `{"status":"degraded","api_status":"available","model_loaded":false,"model_artifact_available":false,"project_version":"0.1.0"}`
- **`GET /model/info` & `POST /predict`:** Return HTTP `503` with `error.code = "MODEL_NOT_READY"` whenever the bundle is missing/unloaded.

---

## 4. Verification Commands

Verify FastAPI directly:

```bash
curl -s http://127.0.0.1:8000/health
curl -s http://127.0.0.1:8000/model/info
curl -s -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"person_age":41,"person_income":45500,"person_home_ownership":"OWN","person_emp_length":3,"loan_intent":"PERSONAL","loan_grade":"B","loan_amnt":10000,"loan_int_rate":12.57,"loan_percent_income":0.22,"cb_person_default_on_file":"N","cb_person_cred_hist_length":12}'
```

Expected canonical sample response:
`default_probability` ≈ `0.1633979039`, `risk_level: "LOW_RISK"`, `decision_threshold: 0.3`.

---

## 5. Connecting the Express BFF & React Frontend

Once FastAPI is reachable over HTTPS (or internal private network):

1. Set `API_BASE_URL` in the Node.js BFF server environment (never in `VITE_*` variables).
2. Restart/start the Express BFF (`NODE_ENV=production npm start`).
3. Verify the BFF reports `mode: "LIVE"`:
   ```bash
   curl -s http://127.0.0.1:3000/api/status
   ```
