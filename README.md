# Credit Risk Scoring System

**Machine Learning Powered Credit Default Risk Assessment**

A professional, modular, portfolio/research prototype that estimates an
applicant's probability of default and classifies the applicant as `LOW_RISK` or
`HIGH_RISK` using **Platt-calibrated probabilities** and a **decision threshold
selected from training out-of-fold predictions and loaded from the model bundle**.
The `CreditRiskPredictor` in `src/inference/predict.py` is the single source of
truth for prediction logic.

> **Scope:** This is a decision-support prototype, not a certified lending
> decision system. It must not replace human review, consumer protections,
> regulatory compliance, fairness assessment, or institution-specific risk
> policy. Probability calibration is implemented and evaluated, but it is not a
> guarantee of real-world reliability. `LOW_RISK` does not mean zero risk.
>
> **Synthetic data:** the checked dataset is synthetic/demo data generated for
> this repository. Results illustrate engineering and evaluation methodology;
> they do **not** demonstrate real-world banking performance.

---

## 1. Project Overview

The application provides:

- Repeatable ingestion, cleaning, train/test splitting, exploratory analysis,
  preprocessing, and feature engineering.
- Baseline **Logistic Regression** and challenger **LightGBM** modeling.
- LightGBM hyperparameter optimization with **Optuna**.
- Leakage-safe **stratified cross-validation**, out-of-fold analysis, and
  candidate comparison across Logistic Regression, Random Forest, Extra Trees,
  HistGradientBoosting, LightGBM, Optimized LightGBM, and XGBoost (when installed).
- **Out-of-fold Platt calibration** fitted on training predictions only, with a
  separately saved calibrator artifact and before/after probability-quality
  evaluation.
- **Decision-threshold governance**: a 0.10–0.90 OOF sweep, documented selection
  metadata, and one canonical threshold stored in the model bundle.
- Complete evaluation metrics (ranking, classification, probability quality),
  confusion matrix, classification report, ROC/PR/calibration curves, final test
  evaluation, and model packaging.
- A packaged scikit-learn pipeline artifact at
  `models/credit_risk_model_bundle.joblib` containing the model, preprocessor,
  calibrator, threshold, feature metadata, and model metadata.
- An inference API, `CreditRiskPredictor`, which performs raw-input validation,
  domain feature engineering, fitted preprocessing transformation, schema
  validation, `predict_proba`, calibration, and threshold classification.
- A **FastAPI** backend with strict **Pydantic v2** schemas, dependency
  injection, application lifespan, health and metadata endpoints, consistent
  errors, request limits, and privacy-safe logging.
- A **Streamlit** dashboard with two sections: **Customer Risk Assessment**
  (FastAPI-backed) and an offline **Model Performance Dashboard** that reads
  aggregate reports from disk and does not need FastAPI.
- **Plotly** visualizations based only on actual API responses or saved reports.
- Comprehensive unit and integration tests (1146 passing in the checked run).

The currently packaged model type in this repository snapshot is
**LogisticRegression**. The project still includes LightGBM and Optuna workflows;
a LightGBM artifact does not imply that LightGBM is the selected production
artifact. Model metadata should be read from `GET /model/info`.

**Packaged model facts verified against `models/credit_risk_model_bundle.joblib`:**

| Fact | Value |
|---|---:|
| Raw input features | 11 |
| Processed model features | 28 |
| Original numerical features | 7 |
| Original categorical features | 4 |
| Engineered numerical features | 3 |
| Probability calibration | Platt scaling (OOF-fitted) |
| Decision threshold | 0.30 |
| Threshold selection | max F1 on calibrated training OOF |
| Project version | 0.1.0 |
| Default probability output | `[0, 1]` |
| Risk levels | `LOW_RISK`, `HIGH_RISK` |

The repository's verified sample prediction is:

```json
{
  "default_probability": 0.1633979039,
  "risk_level": "LOW_RISK",
  "decision_threshold": 0.3
}
```

The uncalibrated probability for the same customer is `0.2439150861`; calibration
maps it to `0.1633979039`. Calibration changes the probability scale, so the
operating threshold is selected on the calibrated scale.

---

## 2. Business Problem

Lenders and risk teams need a repeatable way to estimate the likelihood that a
borrower will default. The goal is to produce a consistent, explainable-in-
terface risk score that can support prioritization, review, monitoring, and
threshold analysis while keeping preprocessing and inference consistent between
training and production.

Business trade-offs include:

- A **false positive** flags a borrower as `HIGH_RISK` when default would not
  occur, potentially causing unnecessary rejection, higher rates, or additional
  review.
- A **false negative** allows a borrower likely to default to pass as
  `LOW_RISK`, potentially increasing credit losses.
- Lower thresholds generally favor recall over precision; higher thresholds
  generally favor precision over recall. The best operating point depends on
  false-positive/false-negative costs, customer harm, capacity, policy, and
  regulation.
- `LOW_RISK` is **not** zero risk, and model output is not a guaranteed loan
  approval or denial.

The configured threshold in this repository is **0.30**, selected by maximizing
F1 on calibrated training OOF predictions (the documented objective). The
previous pre-calibration operating point was 0.40. These thresholds are not
interchangeable because they live on different probability scales. F1 is **not**
a business-cost optimum: 0.40 has higher balanced accuracy and precision but
lower recall in the OOF sweep, and a lender weighting missed defaults more
heavily could justify a lower threshold. Real policy must set explicit
false-positive/false-negative costs.

---

## 3. Dataset Description

Primary raw data: `data/01_raw/credit_risk_data.csv`.

The repository's prepared dataset contains **15,000 customer/loan records**.
There are no missing values in the checked raw CSV, but inference and fitted
preprocessing include imputation for robustness. The target is `loan_status`:

- `0`: no default
- `1`: default

In the checked raw data, **9,411** records are `0`, **5,589** are `1`, and the
observed default rate is **37.26%**. A customer identifier, `customer_id`, and
the target are excluded from model features.

**Provenance and synthetic-data disclaimer:** this repository's checked dataset
is **synthetic/demo credit data**, generated for the project (`make_dataset.py`
contains a deterministic synthetic generator). It is not a verified sample of
real borrowers, and no real customer personal data is published. Synthetic
results cannot establish real-world lending performance, profitability,
fairness, calibration under distribution shift, or regulatory suitability. Any
real-data adaptation would require re-validation with appropriate governance,
consent, privacy controls, and independent review. Checked numeric observations
below describe this synthetic sample only.

The checked data has no missing values, but inference and fitted preprocessing
include imputation for robustness.

### Required raw inputs

**Numerical (7)**

| Feature | Meaning | API validation |
|---|---|---|
| `person_age` | Applicant age in years | integer, 18–120 |
| `person_income` | Annual income | finite number, 1–10,000,000 |
| `person_emp_length` | Employment length in years | finite number, 0–60 |
| `loan_amnt` | Requested/current loan amount | finite number, 1–1,000,000 |
| `loan_int_rate` | Annual interest rate percentage | finite number, 0.01–100 |
| `loan_percent_income` | Loan amount divided by annual income | finite number, 0–10 |
| `cb_person_cred_hist_length` | Credit-history length in years | integer, 0–100 |

**Categorical (4)**

| Feature | Supported categories verified in raw data + fitted encoder |
|---|---|
| `person_home_ownership` | `MORTGAGE`, `OTHER`, `OWN`, `RENT` |
| `loan_intent` | `DEBTCONSOLIDATION`, `EDUCATION`, `HOMEIMPROVEMENT`, `MEDICAL`, `PERSONAL`, `VENTURE` |
| `loan_grade` | `A`, `B`, `C`, `D`, `E`, `F` |
| `cb_person_default_on_file` | `N`, `Y` |

No unsupported categorical values are invented. Unknown fields, missing fields,
invalid numeric values, non-finite numbers (`NaN`, `+inf`, `-inf`), invalid
types, booleans in numerical fields, numeric strings, `None`, out-of-range
values, malformed JSON, and unsupported categorical values are rejected.
`person_age` and `cb_person_cred_hist_length` require integers; other numerical
fields accept finite Python/NumPy real scalar values in range. Categorical values
must match supported fitted-encoder categories. Both FastAPI and
`CreditRiskPredictor.validate_input()` enforce independently; numerical ranges
are shared from `src.validation_contract.NUMERICAL_FEATURE_RANGES`. Both
boundaries are inclusive. Required fields cannot be `None`, empty, or missing;
unexpected fields are rejected.

### Checked numeric observations in the repository

| Feature | Observed minimum | Observed maximum |
|---|---:|---:|
| `person_age` | 20 | 74 |
| `person_income` | 12,000 | 459,000 |
| `person_emp_length` | 0 | 31 |
| `loan_amnt` | 3,000 | 35,000 |
| `loan_int_rate` | 5.50 | 22.50 |
| `loan_percent_income` | 0.01 | 2.92 |
| `cb_person_cred_hist_length` | 1 | 28 |

API validation ranges can be wider than the observed dataset range but are not a
claim that all in-range values are realistic or equally well represented.

---

## 4. Machine Learning Methodology

### End-to-end workflow

```mermaid
flowchart LR
    A[Raw Credit Risk CSV] --> B[Ingestion and Schema Validation]
    B --> C[Cleaning / Prepared Parquet]
    C --> D[Exploratory Data Analysis]
    D --> E[Stratified Train-Test Split]
    E --> F[Domain Feature Engineering]
    F --> G[Fitted Preprocessing Pipeline]
    G --> H[Model Training]
    H --> I[Leakage-Safe Stratified CV]
    H --> J[Candidate Model Comparison - train only]
    H --> K[Optuna Tuning for LightGBM]
    I --> L[Training OOF Predictions]
    L --> CAL[Platt Calibration on OOF]
    CAL --> TH[Threshold Sweep 0.10-0.90 + Selection]
    TH --> M[Model and Threshold Selection]
    J --> M
    K --> M
    M --> N[Final Test Evaluation After Frozen Selection]
    N --> O[Model + Preprocessor + Calibrator + Threshold + Metadata Bundle]
    O --> P[CreditRiskPredictor]
    O --> Q[FastAPI]
    Q --> R[Streamlit Customer Assessment]
    S[Saved aggregate reports] --> T[Streamlit Performance Dashboard]
```

### Data splitting

`src/data/split_data.py` uses deterministic stratified sampling with test size
**0.2**, preserving target class distribution. The original test split is not
used for fitting or preprocessing; it remains reserved for final evaluation
only if no test-set information influenced earlier model or threshold selection.
Preprocessing is fitted on training data only; test data is only transformed.
Cross-validation preprocessing is refitted inside each fold on that fold's
training partition, not on validation data.

### Preprocessing

`FeaturePipelineBuilder.build_preprocessor` creates a scikit-learn
`ColumnTransformer`.

**Numerical pipeline (10 numerical columns after domain features):**

1. `SimpleImputer(strategy="median")`
2. `StandardScaler`

**Categorical pipeline (4 columns):**

1. `SimpleImputer(strategy="constant", fill_value="missing")`
2. `OneHotEncoder(handle_unknown="ignore", sparse_output=False)`

Unknown categorical values at inference do not cause refitting; they are encoded
according to the fitted encoder's `handle_unknown="ignore"` behavior. At the
public FastAPI boundary, categorical values outside the verified supported set
are rejected rather than silently accepted. Nothing is imputed or scaled in the
API.

### Candidate models

1. **Baseline Logistic Regression**
   - L2 regularization
   - `C=1.0`
   - `max_iter=1000`
   - `class_weight="balanced"`
   - `random_state=42`
   - `predict_proba(...)[0, 1]` for default probability

2. **Challenger LightGBM**
   - `LGBMClassifier`
   - gradient-boosted trees for nonlinear relationships and interactions
   - `class_weight="balanced"`
   - deterministic `random_state=42`
   - leakage-safe comparison against the baseline

3. **Optimized LightGBM**
   - Optuna hyperparameter search
   - stratified cross-validation
   - ROC-AUC objective in the implemented `ModelTuner`
   - separate `optimized_lightgbm_model.joblib` artifact when the tuning
     workflow is run

4. **Additional comparison candidates** (`compare_models.py`): Random Forest,
   Extra Trees, HistGradientBoosting, and XGBoost when installed. All candidates
   share the same stratified folds and per-fold preprocessing.

The **currently packaged bundle** contains Logistic Regression, not an
assumption that optimized LightGBM is automatically selected.
`package_model.py` controls packaging. The training-only comparison below shows
Logistic Regression leading on ROC-AUC and Average Precision, so added model
complexity is not currently justified for the packaged artifact.

---

## 5. Feature Engineering

### Raw inputs

The public inference contract has exactly **11 raw features**: 7 numerical + 4
categorical. `CreditRiskPredictor` rejects missing and unexpected raw fields.

### Domain features added before preprocessing

The existing `FeaturePipelineBuilder.engineer_domain_features` adds three numeric
features. With 7 original numerical + 3 added numerical + 4 categorical inputs,
preprocessing produces **28 features**.

```python
safe_income = np.where(
    df["person_income"] <= 0,
    1.0,
    df["person_income"],
)
df["loan_to_income_ratio"] = df["loan_amnt"] / safe_income

emp_len = df["person_emp_length"].fillna(0.5)
safe_emp = np.where(emp_len <= 0, 0.5, emp_len)
df["loan_per_emp_year"] = df["loan_amnt"] / safe_emp

df["risk_burden_index"] = (
    df["loan_int_rate"] * df["loan_percent_income"]
)
```

1. **`loan_to_income_ratio`** — loan burden relative to annual income, with a
   guard against zero/negative income in inference.
2. **`loan_per_emp_year`** — loan amount per year of employment, with fallback
   handling for missing, zero, or negative employment length.
3. **`risk_burden_index`** — interaction between interest rate and loan amount
   relative to income.

The original `loan_percent_income` remains an original input; the added
`loan_to_income_ratio` is a separate engineered field. No feature-engineering
formula is duplicated in FastAPI or Streamlit.

### Processed schema

```text
Original numerical (7)
+ Added numerical (3)
+ One-hot encoded categorical outputs
= 28 processed features
```

The `CreditRiskPredictor` verifies:

- reconstructed processed names == `model.feature_names_in_`
- transformed column count == `model.n_features_in_`
- `model.n_features_in_ == 28`
- transformed rows and names match the training schema
- no preprocessor `fit`, `fit_transform`, or `partial_fit` is called during
  inference

---

## 6. Model Selection

Candidates are compared on **training data only** with ranking and classification
metrics. `src.models.compare_models` reads `data/03_primary/train.parquet`, not
`test.parquet` or `test_features.parquet`. It uses deterministic stratified
five-fold cross-validation; each fold's preprocessing is fitted only on that
fold's training partition; validation folds are evaluated separately; every
training sample receives validation predictions. Final test data cannot influence
candidate selection.

Candidates are Logistic Regression, Random Forest, Extra Trees,
HistGradientBoosting, LightGBM, Optimized LightGBM, and XGBoost when installed.
AUC metrics do not depend on a classification cutoff; threshold-dependent
metrics in the comparison use a shared reference cutoff of 0.50, not the
packaged operating threshold. Optimized LightGBM hyperparameters are read from
an artifact previously tuned on the full training split; **this ordinary CV
evaluation is exploratory and not nested-CV unbiased**. Nested CV was not
implemented, so its scores should be treated as optimistic. Threshold
optimization is separate and uses training OOF predictions, not final test data.

**Training-only CV results (5-fold stratified, reference threshold 0.50)**

Mean across folds from `reports/metrics/cross_validation_results.csv`
(per-fold rows: `cross_validation_fold_results.csv`). These are synthetic-data
repository results, not claims about final test independence or universal model
superiority.

| Model | ROC-AUC | Avg. Precision | F1 | Balanced Acc. | Brier |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | **0.7773** | **0.7103** | 0.6338 | 0.7048 | 0.1883 |
| Optimized LightGBM | 0.7743 | 0.7059 | **0.6339** | **0.7060** | 0.1894 |
| XGBoost | 0.7708 | 0.7017 | 0.5856 | 0.6875 | **0.1806** |
| LightGBM | 0.7644 | 0.6957 | 0.6249 | 0.6993 | 0.1916 |
| Random Forest | 0.7618 | 0.6912 | 0.6180 | 0.6976 | 0.1890 |
| HistGradientBoosting | 0.7615 | 0.6925 | 0.6194 | 0.6942 | 0.1925 |
| Extra Trees | 0.7598 | 0.6900 | 0.6069 | 0.6919 | 0.1878 |

**Logistic Regression leads on ROC-AUC and Average Precision**, is effectively
tied for F1/balanced accuracy, and is not far behind on Brier score. XGBoost has
the best Brier score but materially lower F1 in this configuration. Added model
complexity therefore does not show a meaningful, stable improvement. The
packaged `models/credit_risk_model_bundle.joblib` contains Logistic Regression;
`src.models.package_model` controls packaging. Model metadata is read at runtime
through `GET /model/info`.

Cross-validation estimates stability; it is not a substitute for evaluation on
independent test data. Optimized LightGBM would require proper **nested CV** for
an unbiased hyperparameter-tuning estimate when making stronger claims.
Hyperparameters, calibration, feature sets, class weights, model type, and
operating thresholds must be frozen using training/OOF evidence before final
evaluation; real-data adaptation should use proper nested validation or a
separate validation set.

### Final test independence

The code no longer uses final test data for `compare_models` candidate selection,
Optuna/LightGBM hyperparameter tuning, OOF threshold optimization, feature
selection, preprocessing fitting, or packaging. `evaluate_final_model` reads test
features only for final evaluation. Preprocessing was fitted on training data or
training folds only.

However, **historical test independence cannot be established from current
source, generated reports, or unavailable experiment history.** If final test
data were inspected or used iteratively for earlier model choices, thresholds,
calibration, features, or hyperparameters, existing `reports/metrics/` results
are reproducible but **not proven unbiased**. Existing reports are preserved.
Such contamination cannot be repaired simply by changing `compare_models`.

A defensible independent result requires either proof that test was inaccessible
until one final frozen evaluation, or a **fresh untouched holdout** and re-run
of the complete workflow with all selections made without seeing test results.
If no new independent data exist, a defensible alternative is a documented
training-only nested-CV revalidation estimate, clearly labeled as not an
independent test evaluation; it cannot retroactively restore test independence.

---

## 7. Evaluation Metrics

### Final held-out test evaluation at the selected threshold (0.30)

Source: `reports/metrics/final_model_evaluation.json`, generated from
`src.models.evaluate_final_model` using the packaged Logistic Regression bundle.
The final test split is used for **evaluation only**; calibration fitting and
threshold selection used training OOF predictions. The checked dataset is
synthetic, so these are methodology results, not evidence of real banking
performance.

| Metric | Uncalibrated | Calibrated |
|---|---:|---:|
| ROC-AUC | 0.7883 | 0.7883 |
| Gini (`2 * ROC-AUC - 1`) | 0.5765 | 0.5765 |
| Average Precision | 0.7129 | 0.7129 |
| PR-AUC (trapezoidal) | 0.7127 | 0.7127 |
| Accuracy | 0.5877 | 0.6890 |
| Balanced Accuracy | 0.6519 | 0.7062 |
| Precision | 0.4722 | 0.5599 |
| Recall / sensitivity | 0.9043 | 0.7737 |
| Specificity | 0.3996 | 0.6387 |
| F1 | 0.6204 | 0.6496 |
| F2 | 0.7644 | 0.7188 |
| Negative Predictive Value | 0.8754 | 0.8261 |
| False Positive Rate | 0.6004 | 0.3613 |
| False Negative Rate | 0.0957 | 0.2263 |
| Matthews Correlation Coefficient | 0.3250 | 0.3990 |
| Cohen's Kappa | 0.2563 | 0.3827 |
| Youden's J | 0.3039 | 0.4124 |
| Log Loss | 0.5512 | 0.5262 |
| Brier Score | 0.1853 | 0.1755 |
| Expected Calibration Error | 0.0973 | 0.0180 |
| Calibration Intercept | -0.5244 | 0.0168 |
| Calibration Slope | 1.0216 | 1.0393 |
| Decision threshold | 0.30 | 0.30 |

**Confusion matrix (calibrated @ 0.30)**

| | Predicted no default | Predicted default |
|---|---:|---:|
| **Actual no default** | 1,202 true negatives | 680 false positives |
| **Actual default** | 253 false negatives | 865 true positives |

**How to read the change**

- Platt scaling is monotonic, so it **cannot** change ranking metrics. Observed
  ROC-AUC and Average Precision are identical before/after (0.7883 / 0.7129), and
  no ranking improvement is claimed.
- Probability quality improved on this test evaluation: Brier 0.1853 → 0.1755,
  Log Loss 0.5512 → 0.5262, ECE 0.0973 → 0.0180, calibration intercept
  -0.5244 → 0.0168 (closer to 0), slope 1.0216 → 1.0393 (closer to 1).
- At a fixed 0.30 cutoff, the calibrated scale shifts classifications: precision
  rises 0.4722 → 0.5599 and recall falls 0.9043 → 0.7737. F1 improves
  (0.6204 → 0.6496) while F2 falls (0.7644 → 0.7188), so a lender weighting
  missed defaults more heavily may prefer the uncalibrated scale's higher recall
  at this cutoff - this is a trade-off, not a universal win.
- Calibration was fitted on OOF training predictions, not this test set. Test
  numbers confirm behavior; they did not drive the fit or threshold.

**Saved curve outputs** (aggregate only): `roc_curve.csv`, `pr_curve.csv`,
`calibration_curve.csv`, `confusion_matrix.csv`, `classification_report.csv`,
`final_metrics.csv`, and `threshold_comparison.csv` in `reports/metrics/`.

`reports/metrics/evaluation_metrics.json` is a separate **exploratory** baseline-
vs-LightGBM comparison on the test split using each estimator's native outputs.
It is not used for model selection. Metrics should not be compared across
scripts without checking the threshold, split, and preprocessing behind them.
No metric on this page is invented.

---

## 8. Probability Calibration and Threshold Optimization

The canonical workflow is:

```powershell
.\venv\Scripts\python.exe -m src.models.calibrate_model
```

It reads **only** the training split, generates 5-fold stratified OOF
probabilities, fits Platt scaling on those OOF predictions, sweeps thresholds
from **0.10 to 0.90 in 0.05 increments**, and writes:

- `reports/metrics/threshold_comparison.csv` (aggregate sweep)
- `reports/metrics/calibration_training.json` (before/after OOF quality)
- `reports/metrics/threshold_analysis.json` and `selected_threshold.json`
- `reports/metrics/oof_predictions.csv` (individual-level; git-ignored)

The individual-level OOF file is local only; only aggregate reports are
published.

Classification uses:

```python
predicted_default = default_probability >= decision_threshold
```

- `LOW_RISK` when `default_probability < decision_threshold`
- `HIGH_RISK` when `default_probability >= decision_threshold`

**Selection result:** the documented objective is **maximum F1** (tie-break:
balanced accuracy, precision, recall, then the higher threshold). On calibrated
training OOF predictions it selects **0.30**. Comparison with the legacy 0.40
operating point on the same calibrated OOF sweep:

| OOF metric | 0.30 (selected) | 0.40 |
|---|---:|---:|
| F1 | **0.6370** | 0.6325 |
| F2 | **0.7007** | 0.6301 |
| Balanced Accuracy | 0.6953 | **0.7077** |
| Precision | 0.5531 | **0.6366** |
| Recall | **0.7508** | 0.6285 |
| Specificity | 0.6398 | **0.7870** |
| False Positive Rate | 0.3602 | **0.2130** |
| False Negative Rate | **0.2492** | 0.3715 |

`selected_threshold.json` records the threshold value, selection metric and
rule, positive class (`loan_status == 1`), OOF strategy (`StratifiedKFold`),
fold count (5), random state (42), model identifier (packaged Logistic
Regression baseline), and dataset identifier (`train_split`). The bundle stores
the same threshold; inference, FastAPI, and Streamlit read it and do not
override it. A governance test verifies agreement across all layers.

**Trade-off explanation.** Lowering the threshold flags more applicants: recall
rises and fewer defaults are missed (lower false-negative rate), but more
creditworthy applicants are flagged (higher false-positive rate, lower
specificity and precision). Raising it does the opposite. The F1 objective
weights precision and recall equally; it is **not** business-cost optimization.
0.40 has better balanced accuracy and precision, 0.30 has better recall and F1.
Real policy must set explicit false-positive vs. false-negative costs, review
capacity, customer harm, and fairness constraints.

The legacy `threshold_analysis.py` (uncalibrated OOF) and
`threshold_analysis_metrics.py` (regenerates the sweep from saved OOF) remain
available for reproducibility but are not the canonical selection path.

---

## 9. Inference Architecture

```mermaid
flowchart TD
    C[Customer raw input] --> V[CreditRiskPredictor.validate_input]
    V --> DF[1-row raw DataFrame in packaged raw-feature order]
    DF --> FE[FeaturePipelineBuilder.engineer_domain_features]
    FE --> P[Fitted preprocessor.transform only - never fit]
    P --> S[Validate 28 processed names + shape]
    S --> M[Fitted model.predict_proba]
    M --> RAW[raw_probability = P(default=1)]
    RAW --> CAL[Fitted Platt calibrator.transform - never fit]
    CAL --> PROB[default_probability = calibrated P(default=1)]
    PROB --> T{probability >= bundle.decision_threshold?}
    T -->|Yes| H[HIGH_RISK]
    T -->|No| L[LOW_RISK]
    H --> O[default_probability + risk_level + decision_threshold]
    L --> O
```

`CreditRiskPredictor.predict()` returns:

```json
{
  "default_probability": 0.1633979039,
  "risk_level": "LOW_RISK",
  "decision_threshold": 0.3
}
```

`default_probability` is returned as a **full-precision float** after Platt
calibration. `risk_level` is computed from that unrounded calibrated
probability: `HIGH_RISK` when
`default_probability >= decision_threshold`, otherwise `LOW_RISK`. Formatting for
display happens only in the UI, using precision-aware formatting that never
contradicts the unrounded classification; API serialization does not round. The
`PredictionResponse` schema rejects a contradictory probability/risk pair and
non-finite or out-of-range values. The bundle key is **`decision_threshold`**,
not `threshold`. The threshold is loaded from the model bundle (currently
**0.30**) and is not changed by display formatting. Feature engineering,
imputation, scaling, one-hot encoding, model prediction, calibration, threshold
comparison, and risk classification are **not duplicated** in FastAPI or
Streamlit.

### Model bundle

`models/credit_risk_model_bundle.joblib` contains:

- `model`
- `preprocessor`
- `calibrator` (Platt calibrator, or `None` when calibration is unavailable)
- `decision_threshold`
- `raw_features`
- `numerical_features`
- `categorical_features`
- `added_numerical_features`
- `model_feature_count`
- `preprocessor_feature_count`
- `project_version`
- `calibration_metadata`
- `threshold_metadata`
- `feature_metadata`
- `model_metadata`

Required inference keys are checked at construction. The calibrator is optional
for backward compatibility with older bundles; when present it must be fitted.
Model artifacts are not modified by serving or testing.

---

## 10. FastAPI Architecture

Application: `src.api.main:app`

```mermaid
flowchart LR
    Client[Streamlit / API Client] --> HTTP[FastAPI]
    HTTP --> Schema[CustomerRiskRequest - 11 raw fields, extra forbid]
    Schema --> DI[Depends(get_predictor)]
    DI --> Predictor[CreditRiskPredictor.predict]
    Predictor --> Response[PredictionResponse]
    Response --> Client
    Startup[Lifespan startup] --> Load[Build CreditRiskPredictor once]
    Load --> DI
    Shutdown[Lifespan shutdown] --> Release[Release predictor reference]
    Errors[Consistent error handlers] -.-> HTTP
```

### Endpoints

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/` | Basic API name, version, description, and navigation links |
| `GET` | `/health` | API availability, model-loaded status, artifact availability, version |
| `GET` | `/model/info` | Safe model type, version, raw/processed counts, threshold |
| `POST` | `/predict` | Validate one raw customer and return a risk prediction |
| `GET` | `/docs` | Swagger UI OpenAPI documentation |
| `GET` | `/redoc` | ReDoc OpenAPI documentation |
| `GET` | `/openapi.json` | Generated OpenAPI schema |

### Request

```json
{
  "person_age": 41,
  "person_income": 45500.0,
  "person_home_ownership": "OWN",
  "person_emp_length": 3,
  "loan_intent": "PERSONAL",
  "loan_grade": "B",
  "loan_amnt": 10000,
  "loan_int_rate": 12.57,
  "loan_percent_income": 0.22,
  "cb_person_default_on_file": "N",
  "cb_person_cred_hist_length": 12
}
```

### Response

```json
{
  "default_probability": 0.1633979039,
  "risk_level": "LOW_RISK",
  "decision_threshold": 0.3
}
```

`default_probability` is the calibrated probability. `/model/info` reports the
same bundle threshold (`0.30`) and model type (`LogisticRegression`).

### Validation and errors

All request fields are required. Numeric fields reject booleans, strings,
`NaN`, infinities, wrong types, invalid values, and out-of-range values.
Categorical fields accept only supported values. `extra="forbid"` rejects
unexpected inputs. HTTP **422** is returned for request validation; HTTP **503**
for model not ready; HTTP **500** for prediction/internal failures; HTTP **404**
for unknown routes; appropriate 4xx HTTP codes are returned for framework
errors. Errors share this envelope:

```json
{
  "error": {
    "code": "VALIDATION_ERROR",
    "message": "Request validation failed. Check the request fields and try again.",
    "details": [
      {
        "field": "body.loan_grade",
        "message": "Input should be 'A', 'B', 'C', 'D', 'E' or 'F'",
        "type": "enum"
      }
    ]
  }
}
```

Offending customer values, `input`, internal `ctx`, stack traces, artifact paths,
configuration paths, secrets, and internal exception messages are not returned.
`details` is omitted when empty. Unexpected server errors return a generic safe
message.

### Startup/shutdown, DI, and safety

- Predictor is constructed once in FastAPI **lifespan**, not per request.
- `get_predictor` returns application-scoped state.
- `app.dependency_overrides[get_predictor]` supports tests or alternate
  predictors.
- Model-loading failure starts a degraded service so `/health` can report it;
  `/predict` and `/model/info` return safe 503 errors. When the artifact is
  available at startup, model loading occurs once.
- Shutdown clears predictor references and logs service shutdown.
- If the model cannot load, `model_artifact_available` reflects artifact
  presence while `model_loaded=false`; no internal paths are exposed.
- Structured logs record startup/shutdown, model-loading status, request
  method/path, status, duration, request IDs, risk level, safe error type/code,
  and prediction request/failure events.
- **Customer data, request bodies, income, age, customer IDs, predictions
  involving customer details, passwords, tokens, secrets, and internal stack
  traces are not logged.** Offending `input`, validation `ctx`, raw bodies, and
  exception messages are stripped/sanitized.
- `LOG_LEVEL` controls logging level. No secrets are required for local use.

---

## 11. Streamlit Dashboard

Application: `app/streamlit_app.py`

```mermaid
flowchart LR
    User[Financial Risk Analyst / Reviewer] --> Form[Customer Input Form]
    Form --> Validation[Required + Range + Category Validation]
    Validation --> Client[CreditRiskAPIClient]
    Client -->|HTTP POST /predict| API[FastAPI]
    API --> Client
    Client --> Result[Probability + Classification + Threshold]
    Result --> Charts[Plotly Gauge + Probability Comparison]
    Result --> Explanation[Simple Non-Causal Explanation]
    Health[CreditRiskAPIClient.check_health] --> Header[API Connection Status]
```

### Dashboard sections

1. **Header** — `Credit Risk Scoring System`; `Machine Learning Powered Credit
   Default Risk Assessment`; API online/offline; model readiness.
2. **Customer Input Form** — all 11 raw fields, no engineered fields, strict
   validation, supported categorical choices, clear labels/help, primary
   **Predict Credit Risk** button.
   - **Personal Information:** age, annual income, home ownership.
   - **Employment Information:** employment length.
   - **Loan Information:** loan amount, interest rate, percent income, purpose,
     grade.
   - **Credit History:** history length, default on file.
3. **Prediction Results** — `Default Probability` as a percentage,
   `Risk Classification` (`LOW_RISK` / `HIGH_RISK`), `Decision Threshold`, and
   a plain-language reminder that classification compares probability with the
   configured threshold. `LOW_RISK` is not zero risk.
4. **Risk Visualization** — actual-response **Plotly probability gauge** with a
   threshold marker and **probability vs. threshold** chart. Reusable
   `risk_classification_chart` is also provided. No historical predictions,
   fabricated performance, or fabricated SHAP values are shown.
5. **Prediction Explanation** — definitions of probability and threshold; which
   side of threshold the customer is on; `probability >= threshold → HIGH_RISK`,
   otherwise `LOW_RISK`. It explicitly avoids claiming **causal explanations**.
   The repository contains LightGBM SHAP tooling, but it requires a fitted
   LightGBM model; it is not safely attached to the currently packaged
   LogisticRegression artifact, so no SHAP values are fabricated or invented.

### Navigation and two dashboard sections

The sidebar radio switches between two pages:

**A. Customer Risk Assessment** (`render_input_form` →
`CreditRiskAPIClient` → `render_prediction_result`)

- All 11 raw fields with range/category validation before submission.
- Loading spinner while FastAPI is called; graceful offline/timeout/HTTP/
  malformed-response errors; stale predictions are cleared on failure.
- Result shows calibrated default probability as a percentage, risk category,
  decision threshold, a LOW/HIGH risk badge, Plotly gauge/comparison charts, and
  a non-causal explanation of the threshold rule.

**B. Model Performance Dashboard** (`app/components/performance_dashboard.py`)

- Loads aggregate reports from `reports/metrics/` on disk; **FastAPI is not
  required**.
- Five main metric cards: ROC-AUC, Average Precision, F1, Balanced Accuracy,
  Brier Score.
- Calibration before/after tables, complete classification metrics, probability
  quality metrics (Log Loss, Brier, ECE, calibration intercept/slope).
- Confusion matrix heatmap, ROC curve, Precision-Recall curve, calibration
  (reliability) curve, decision-threshold analysis with FP/FN trade-off chart,
  cross-validation model comparison, per-class report, and a limitations panel.
- Tables are rendered as Markdown rather than `st.dataframe`, avoiding a PyArrow
  dependency; charts use Plotly.
- Displays an explicit synthetic-data disclaimer.

### Styling

The dashboard uses responsive wide layout, custom CSS, cards, consistent
spacing, professional typography, status pills, risk badges, sectioned forms,
Plotly theming, mobile-friendly columns, and a restrained financial/banking
visual style. No screenshots are included because none were generated from a
rendered visual inspection; automated Streamlit AppTests verify rendering and
actual API output separately.

### Connection errors

If FastAPI is offline, slow, returns HTTP errors, returns malformed JSON, or
returns an invalid prediction schema, Streamlit shows a clear error and does not
render stale predictions. Required backend message:

> Start the FastAPI backend and retry. Check `API_BASE_URL` and `GET /health`.

Check connection details in Windows PowerShell:

```powershell
$env:API_BASE_URL = "http://127.0.0.1:8000"
Invoke-RestMethod -Uri "$env:API_BASE_URL/health" -Method Get
```

---

## 12. API Client

Reusable client: `app.services.api_client.CreditRiskAPIClient`

Responsibilities:

- `predict(customer_data)` — POST raw fields to `/predict`, return validated
  `PredictionResponse`.
- `check_health()` — GET `/health`, return validated `HealthResponse`.
- `get_model_info()` — GET `/model/info`, return validated `ModelInfoResponse`.
- `close()` / context-manager support — close internally created sessions.
- Optional session injection for tests/mocks.

**Error types**

- `APIClientError` — base client error
- `APIConnectionError` — connection refused, DNS/network failure, timeout, etc.
- `APIHTTPError` — non-2xx response; includes `status_code`
- `APIResponseError` — malformed JSON or invalid/missing response structure

The client uses JSON `requests`, explicit timeouts, clear messages, no embedded
secrets, and strict Pydantic response validation. It rejects wrong types,
missing fields, unexpected fields, non-finite/out-of-range probabilities,
unsupported `risk_level`, invalid thresholds, malformed JSON, and invalid health/
metadata responses. Server error messages are surfaced only when provided in a
recognized safe `error.message` / `detail` field; raw response bodies are not
returned as successful results.

### Configuration

```powershell
$env:API_BASE_URL = "http://127.0.0.1:8000"
$env:REQUEST_TIMEOUT_SECONDS = "10"
```

Defaults: `API_BASE_URL=http://127.0.0.1:8000`, timeout **10 seconds**.
See `.env.example`. Never commit real secrets. A deployment secret manager or
your launcher can inject environment variables; no secret is hardcoded.

---

## 13. Project Structure

```text
credit_risk_scoring/
├── app/
│   ├── streamlit_app.py             # Dashboard layout, state, orchestration
│   ├── components/
│   │   ├── __init__.py
│   │   ├── input_form.py            # 11-field organized customer form
│   │   ├── prediction_result.py     # Metrics, badge, explanation, charts
│   │   ├── performance_dashboard.py # Offline reports page (no FastAPI/PyArrow)
│   │   └── charts.py                # Plotly probability visualizations
│   └── services/
│       ├── __init__.py
│       └── api_client.py            # FastAPI HTTP client + response checks
├── config/
│   ├── config.yaml                  # Existing project/schema configuration
│   └── logging.yaml                 # Empty placeholder; logging uses src.api.logging_config
├── data/                            # Existing raw/intermediate/primary/feature data
│   ├── 01_raw/
│   ├── 02_intermediate/
│   ├── 03_primary/
│   ├── 04_feature_store/
│   └── 04_feature/
├── models/                          # Local artifacts; excluded from publication
│   ├── credit_risk_model_bundle.joblib  # local only, ignored
│   ├── logistic_regression_baseline.joblib  # local only, ignored
│   ├── lightgbm_model.joblib           # local only, ignored
│   ├── optimized_lightgbm_model.joblib # local only, ignored
│   ├── probability_calibrator.joblib   # local only, ignored
│   └── preprocessor.joblib             # local only, ignored
├── reports/metrics/                 # Existing generated evaluation reports
├── src/
│   ├── api/
│   │   ├── __init__.py
│   │   ├── main.py                  # FastAPI lifespan, routes, error handlers
│   │   ├── schemas.py               # Request/response/metadata/error schemas
│   │   ├── dependencies.py          # Predictor construction + DI + paths
│   │   ├── exceptions.py            # Safe API exception types
│   │   └── logging_config.py        # Privacy-safe logging setup
│   ├── data/                        # Ingestion, cleaning, config, splitting
│   ├── features/
│   │   └── build_features.py        # Fitted preprocessing + domain features
│   ├── evaluation/
│   │   ├── metrics.py               # Shared metrics, curves, compact summaries
│   │   └── thresholds.py            # Threshold sweep, selection, governance
│   ├── calibration.py               # Platt calibrator artifact
│   ├── inference/
│   │   ├── predict.py               # CreditRiskPredictor (single source of truth)
│   │   └── smoke_test.py            # Existing real inference smoke test
│   └── models/                      # Training, tuning, CV, calibration, eval, packaging, SHAP
│       ├── oof.py                   # Leakage-safe OOF probability helper
│       └── calibrate_model.py       # OOF Platt fit + threshold selection
├── tests/
│   ├── unit/
│   │   ├── test_api.py
│   │   ├── test_api_client.py
│   │   ├── test_frontend_components.py
│   │   ├── test_inference.py
│   │   ├── test_evaluation_metrics.py      # metric correctness + degenerate cases
│   │   ├── test_calibration.py             # Platt fitting + OOF isolation
│   │   ├── test_threshold_optimization.py  # sweep + selection
│   │   ├── test_threshold_governance.py    # bundle/API/Streamlit consistency
│   │   ├── test_calibrated_inference.py    # calibrated loading + prediction
│   │   ├── test_oof_reproducibility.py     # coverage/folds/order/reproducibility
│   │   ├── test_prediction_contract.py     # response schema + rounding boundaries
│   │   └── test_final_evaluation_reports.py
│   └── integration/
│       ├── test_api_integration.py
│       ├── test_streamlit_app.py    # rendering integration tests
│       └── test_performance_dashboard.py
├── .env.example
├── pyproject.toml
├── README.md
└── requirements.txt
```

---

## 14. Installation

### Windows PowerShell

```powershell
# Clone repository
git clone <your-repository-url>
Set-Location .\credit_risk_scoring

# Python 3.13 virtual environment
python -m venv venv
.\venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
python -m pip install -r requirements.txt

# Confirm packaged model and repository configuration are present
Test-Path .\models\credit_risk_model_bundle.joblib
Test-Path .\config\config.yaml

# Optional environment configuration
Copy-Item .env.example .env
```

PowerShell execution policy may require running this once **for your user**:

```powershell
Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
```

Set environment variables for the current PowerShell session instead of editing
`.env` if you do not use a `.env` loader in your launcher:

```powershell
$env:API_BASE_URL = "http://127.0.0.1:8000"
$env:REQUEST_TIMEOUT_SECONDS = "10"
$env:LOG_LEVEL = "INFO"
```

No retraining is required for inference when
`models/credit_risk_model_bundle.joblib` is included. The local repository
snapshot contains the packaged model. `.gitignore` excludes root `models/`,
including `models/credit_risk_model_bundle.joblib`; it does not stage, commit,
or publish anything. Source-only clones should restore a verified artifact from
your model registry or run the existing training + packaging workflows
separately. Never replace a verified artifact accidentally.

### Dependency organization

`requirements.txt` includes runtime packages (FastAPI, Uvicorn, Streamlit,
Plotly, Requests, Pydantic, Joblib, Pandas, NumPy, scikit-learn, LightGBM,
Optuna, SHAP, Matplotlib, etc.) and testing/code-quality tools. `pyproject.toml` contains
project metadata, package discovery, pytest, Black, Flake8, and coverage
configuration. For a production deployment, install a separate runtime-only
requirements set or use `pyproject.toml` extras; no packages are required by
this API beyond the project requirements.

### Reproducible locked installation

For the verified **CPython 3.13** environment, `pylock.toml` records exact
versions, transitive dependencies, artifact URLs, and SHA-256 hashes. With
recent pip supporting PEP 751, use this instead of `requirements.txt`:

```powershell
python -m pip install --upgrade pip
python -m pip install -r pylock.toml
```

`pip lock` was used to regenerate it from `requirements.txt`. The checked lock
was generated and tested on **CPython 3.13.4 / Windows**; other Python versions
or platforms need a regenerated, tested lock rather than silently reusing this
snapshot. The simpler `pip install -r requirements.txt` path remains available.

**Requirements version note:** NumPy permits current Python 3.13-compatible
releases; scikit-learn is capped before `1.10` because the checked artifact was
serialized with `1.9.1`. The checked lock pins `scikit-learn==1.9.1`. No model
artifact or trained version was changed.

### Training and report regeneration (not needed for inference)

With the synthetic data available, the workflow is:

```powershell
# Data (only needed if data/ is empty)
.\venv\Scripts\python.exe -m src.data.make_dataset
.\venv\Scripts\python.exe -m src.data.split_data

# Features and models
.\venv\Scripts\python.exe -m src.features.build_features
.\venv\Scripts\python.exe -m src.models.train_model
.\venv\Scripts\python.exe -m src.models.tune_model          # optional; Optuna, slow
.\venv\Scripts\python.exe -m src.models.compare_models      # training-only CV

# Calibration -> threshold -> bundle -> one final test evaluation
.\venv\Scripts\python.exe -m src.models.calibrate_model
.\venv\Scripts\python.exe -m src.models.package_model
.\venv\Scripts\python.exe -m src.models.evaluate_final_model
```

`calibrate_model` must run before `package_model`, and both must run before
`evaluate_final_model` so the bundle and threshold metadata stay consistent.
Model artifacts are not rebuilt by FastAPI or Streamlit. Do not run
data-generation or training commands against valuable raw data or artifacts
without a backup.

---

## 15. Running the Application

Two separate processes are required.

### Terminal 1 — Backend

```powershell
.\venv\Scripts\Activate.ps1
Set-Location .\credit_risk_scoring   # only if not already in project root
$env:LOG_LEVEL = "INFO"

uvicorn src.api.main:app --reload
```

Or explicitly bind localhost:

```powershell
uvicorn src.api.main:app --reload --host 127.0.0.1 --port 8000
```

### Terminal 2 — Streamlit frontend

```powershell
.\venv\Scripts\Activate.ps1
Set-Location .\credit_risk_scoring   # only if not already in project root
$env:API_BASE_URL = "http://127.0.0.1:8000"

streamlit run app/streamlit_app.py
```

**Run commands from the repository root** (the directory containing
`pyproject.toml`, `config/`, `models/`, `src/`, and `app/`). Paths in the app
are repository-relative or derived from `__file__`, not machine-specific.

### Local URLs

- FastAPI service: <http://127.0.0.1:8000>
- Swagger UI: <http://127.0.0.1:8000/docs>
- ReDoc: <http://127.0.0.1:8000/redoc>
- OpenAPI JSON: <http://127.0.0.1:8000/openapi.json>
- Health: <http://127.0.0.1:8000/health>
- Model info: <http://127.0.0.1:8000/model/info>
- Predict: `POST` <http://127.0.0.1:8000/predict>
- Streamlit dashboard: <http://localhost:8501> (normally also
  <http://127.0.0.1:8501>)

### Running without virtual-environment activation

```powershell
.\venv\Scripts\python.exe -m uvicorn src.api.main:app --reload
```

```powershell
.\venv\Scripts\python.exe -m streamlit run app/streamlit_app.py
```

---

## 16. API Documentation

Open `/docs` for interactive Swagger UI or `/redoc`. `/openapi.json` exposes the
generated schema. `POST /predict` request/response schemas are generated from
Pydantic. Categorical enums, numeric constraints, required fields, `422`, `500`,
and `503` responses, application metadata, and `extra="forbid"` are documented.

### Example PowerShell prediction request

```powershell
$headers = @{ "Content-Type" = "application/json" }

$body = @{
    person_age = 41
    person_income = 45500.0
    person_home_ownership = "OWN"
    person_emp_length = 3
    loan_intent = "PERSONAL"
    loan_grade = "B"
    loan_amnt = 10000
    loan_int_rate = 12.57
    loan_percent_income = 0.22
    cb_person_default_on_file = "N"
    cb_person_cred_hist_length = 12
} | ConvertTo-Json

Invoke-RestMethod `
    -Uri "http://127.0.0.1:8000/predict" `
    -Method Post `
    -Headers $headers `
    -Body $body
```

### Example Python `requests` request

```python
import requests

customer = {
    "person_age": 41,
    "person_income": 45500.0,
    "person_home_ownership": "OWN",
    "person_emp_length": 3,
    "loan_intent": "PERSONAL",
    "loan_grade": "B",
    "loan_amnt": 10000,
    "loan_int_rate": 12.57,
    "loan_percent_income": 0.22,
    "cb_person_default_on_file": "N",
    "cb_person_cred_hist_length": 12,
}

response = requests.post(
    "http://127.0.0.1:8000/predict",
    json=customer,
    timeout=10,
)
response.raise_for_status()
print(response.json())
```

### Inference smoke test

```powershell
python -m src.inference.smoke_test
```

In the project virtual environment, `python` refers to
`.\venv\Scripts\python.exe` after activation. Expected verified sample output:

```text
default_probability      : 0.1633979039
risk_level               : LOW_RISK
decision_threshold       : 0.3
```

---

## 17. Testing

```powershell
python -m pytest
```

Separate test groups:

```powershell
python -m pytest tests/unit
python -m pytest tests/integration
python -m pytest tests/unit tests/integration
python -m pytest -q
```

With explicit coverage:

```powershell
python -m pytest --cov=src --cov=app --cov-report=term-missing
```

### Tests included

**Backend**

- root, health, model metadata, safe metadata
- OpenAPI + Swagger availability
- valid prediction
- exactly 11 raw inputs passed to `CreditRiskPredictor`
- no API-side feature engineering / preprocessing
- all missing fields, invalid numeric values, non-finite values, out-of-range
  values, invalid categorical values, unexpected fields, malformed JSON/content
- supported categorical options match actual dataset + fitted encoder
- response schema and consistent error envelope
- invalid requests never call predictor
- model-not-ready, prediction failure, no internal exception/path leakage
- safe logging; no customer data logged
- startup and shutdown; predictor loaded once through lifespan; DI overrides

**Inference**

- existing smoke test still passes
- actual bundle keys and `decision_threshold` (not `threshold`)
- bundle contains model, preprocessor, fitted calibrator, threshold, feature
  metadata, and model metadata
- raw + processed + added + original feature schema
- exactly **28** processed features
- correct processed feature names
- no `fit`, `fit_transform`, or `partial_fit` refitting
- calibrator is applied before thresholding; invalid calibrator output rejected
- probability + response keys + risk level
- decision threshold comes from actual bundle
- verified sample customer output
- model artifact remains unchanged

**Evaluation, calibration, and threshold**

- metric correctness for known confusion matrices; F1 vs F2; Brier/log loss
- degenerate cases: all-zero, all-one, one-class truth/predictions, empty
  inputs; all confusion matrices 2×2 with no unexpected sklearn warnings
- Platt fitting, monotonicity, serialization, input validation
- OOF coverage: exactly one prediction per training row, disjoint per-fold
  train/validation rows, train-only preprocessing, positive-class orientation,
  stable feature order, fixed-seed reproducibility
- threshold sweep 0.10–0.90, F1 selection and deterministic tie-breaking
- canonical threshold agreement across bundle, inference, FastAPI, Streamlit,
  and saved evaluation reports; governance metadata present
- calibration workflow reads the training split only

**Frontend / API client**

- successful response
- connection refused, timeout, HTTP error, malformed JSON, invalid response
- required fields, numeric/categorical validity, probability/threshold ranges,
  risk-level validation, unexpected response fields
- API base URL environment variable
- actual-response Plotly gauge, threshold comparison, classification chart
- Streamlit rendering, form submission, title, results, offline error handling
  (manual + automated checks; no live external service for unit tests)

**Integration**

- real packaged LogisticRegression through FastAPI `TestClient`
- verified sample customer output `0.1633979039 / LOW_RISK / 0.3`
- invalid request rejection
- OpenAPI
- model metadata `LogisticRegression / 11 / 28 / 0.3 / 0.1.0`
- offline `CreditRiskAPIClient` connection error
- artifact hash unchanged
- Streamlit rendering and session-state prediction output
- offline performance dashboard rendering (no FastAPI required)

**Checked validation results (this implementation):** full suite
`1146 passed, 1 warning` (third-party Starlette/httpx deprecation only);
`compileall` clean; live Uvicorn `/health` healthy, `/predict` 200 for the sample
customer, invalid payload 422, `/docs` and `/openapi.json` 200; Streamlit
`/_stcore/health` 200 and page 200 with FastAPI stopped; offline performance
dashboard covered by AppTest. Ruff/Flake8/Mypy/Black are configured in
`pyproject.toml` but were not installed in the checked environment, so they were
not run. No tests are claimed that were not executed.

No external service, real customer data, network model download, or live trading/
lending system is used in automated tests. SHAP outputs are not fabricated.

---

## 18. Limitations

- **Synthetic dataset:** the checked data are synthetic/demo records, not real
  borrowers. Results demonstrate engineering and evaluation methodology only;
  they do not establish real-world banking performance, calibration under real
  distributions, profitability, or fairness. Real-data adaptation requires
  re-validation and governance.
- **Dataset representativeness:** performance depends on whether training data
  reflects future applicants, geography, time, product mix, underwriting policy,
  economic conditions, protected groups, and real repayment outcomes. Observed
  repository metrics do not establish future performance.
- **Historical bias:** historical labels and features can encode past exclusion,
  discrimination, reporting differences, proxy effects, or policy artifacts;
  model learning can perpetuate or amplify them.
- **Probability calibration:** Platt scaling is fitted on training OOF
  predictions and improved Brier/log loss/ECE/calibration intercept and slope on
  the checked synthetic evaluation. This does not guarantee calibration on new
  populations or over time; ROC-AUC/PR-AUC cannot improve under monotonic
  calibration, and no such improvement is claimed. Calibration drift
  monitoring, out-of-time validation, and recalibration are still required.
- **Decision threshold assumptions:** **0.30** reflects the packaged artifact and
  an OOF F1-maximization choice in this repository, not universal optimality.
  0.40 has higher OOF balanced accuracy and precision but lower recall. Real
  thresholds require explicit false-positive/false-negative costs, customer
  impact, capacity, risk appetite, regulatory constraints, and business value.
- **False positive costs:** incorrectly flagging `HIGH_RISK` can cause unfair
  denial, unnecessary scrutiny, higher rates, emotional harm, or lost revenue.
- **False negative costs:** incorrectly returning `LOW_RISK` can permit default,
  loss, increased risk concentration, or reputational harm. Optimizing F1 alone
  may not match business costs.
- **Model quality:** moderate held-out ranking performance, class imbalance,
  `class_weight="balanced"`, imputation, unknown-category handling, and
  regularization can affect results. There is no guarantee of accuracy for an
  individual. Model degradation requires monitoring and retraining with proper
  approvals.
- **Feature/context limitations:** only 11 available fields are used; omitted
  financial, behavioral, macroeconomic, psychometric, verified repayment,
  applicant-context, or alternative-data factors can matter. Derived features
  are not causal findings.
- **Fairness and disparate impact:** no fairness audit across protected classes,
  equalized odds, demographic parity, disparate impact, individual fairness, or
  counterfactual testing is claimed. Unsupported protected attributes in this
  dataset do not prove absence of proxy discrimination.
- **Regulatory and legal compliance:** no claim is made regarding consumer
  credit law, ECOA, FCRA, GDPR, adverse-action notices, model-risk management,
  auditability, data minimization, security, privacy, insurance, banking
  regulation, or jurisdiction-specific requirements. Legal/compliance review is
  mandatory.
- **Not certified for real credit approval:** no independent validation,
  production governance, security hardening, access control, consent,
  retention, disaster recovery, champion/challenger review, human-review design,
  or regulatory certification has been performed. Human oversight and appropriate
  validation are required before any real-world use.
- **Explanations:** current outputs explain **which side of a threshold** a score
  is on, not **why** a customer will or will not default. No causal or fabricated
  SHAP explanations are provided. Any SHAP integration would need compatible
  model-specific validation and review.
- **API/dashboard scope:** local HTTP service + single-customer dashboard;
  authentication, rate limiting at a reverse proxy, tenancy, audit logging,
  persistence, concurrency testing, model-version routing, secrets management,
  TLS, batch scoring, SHAP API, and horizontal scaling are future work.

---

## 19. Future Improvements

1. Nested cross-validation, out-of-time backtests, repeated seeds, data slicing,
   subgroup evaluation, and confidence intervals.
2. Calibration monitoring on real data: reliability curves by segment and time,
   isotonic or beta calibration comparison, and recalibration triggers.
3. Formal fairness evaluation across protected classes, proxy analysis,
   disparate-impact testing, equalized-odds/precision trade-offs, and mitigation.
4. Business-cost threshold optimization incorporating false-positive and
   false-negative costs, customer harm, capacity, and profit/loss scenarios;
   the current 0.30 is an F1 choice, not a cost optimum.
5. Champion/challenger LightGBM vs Logistic Regression reevaluation with proper
   nested tuning, calibration, fairness, and final independent test comparison.
6. Compatible per-prediction explanations: local/global SHAP for LightGBM,
   coefficient contributions for Logistic Regression, or model-agnostic
   explanations with verified outputs and explicitly non-causal language.
7. Data drift, prediction drift, calibration drift, subgroup drift, outcome
   monitoring, alerting, model versioning, reproducible pipelines, artifact
   registry, and scheduled retraining with approval.
8. API authentication/authorization, role-based access, rate limiting, request
   IDs propagated end-to-end, CORS policy, TLS, secrets management, audit logs,
   structured telemetry, graceful degradation, load testing, containerization,
   CI/CD, health/readiness split, and secure deployment.
9. Batch predictions, asynchronous jobs, versioned schemas, backwards
   compatibility, adverse-action reporting, human-in-the-loop review, policy
   rules, and an institution-specific governance/model-risk framework.
10. Expanded automated accessibility, responsive visual testing, screenshots
    from an actual rendered dashboard, E2E browser tests, API contract tests,
    and generated documentation.

---

## 20. Full-Stack Deployment (FastAPI + Express BFF + React)

The React/TypeScript dashboard and Express BFF live in this same repository
(`client/`, `server.ts`, `deployment/full-stack/`). The browser never calls
FastAPI directly:

```text
HTTPS -> Caddy -> Express BFF (public /api/*) -> FastAPI (private network) -> model bundle
```

From the repository root, after generating the model bundle:

```powershell
Copy-Item deployment\full-stack\.env.example .env
# Set CADDY_DOMAIN, DOMAIN_EMAIL, and BFF_UPSTREAM_TOKEN in .env
docker compose -f deployment\full-stack\docker-compose.yml up --build -d
```

`BFF_UPSTREAM_TOKEN` enables server-to-server auth (`X-BFF-Token`) between the
BFF and FastAPI; direct FastAPI requests without it return HTTP 401. The BFF
additionally applies per-IP rate limiting, security headers, a 64 KB body
limit, strict validation, and sanitized logging. See `FRONTEND_README.md` and
`deployment/full-stack/` for the complete deployment runbook. The dataset is
synthetic; this is a portfolio/research prototype, not validated banking
software.

---

## 21. Static Frontend Deployment (WordPress shared hosting)

The React dashboard in `client/` builds to a purely static `dist/` via
`npm run build`. It can be uploaded to ordinary WordPress shared hosting (no
Node.js required) using the guide in `deployment/wordpress/DEPLOYMENT.md`.
`VITE_API_BASE_URL` points at the public Express BFF; the BFF communicates
privately with FastAPI. The frontend contains no secrets, no model artifacts,
and no backend code. The Streamlit application remains available as the
visual/functional reference implementation. All results use a synthetic dataset
and are experimental, not validated lending decisions.

---

## Model Disclaimer

**Credit Risk Scoring System is a portfolio demonstration and decision-support
prototype, not certified lending software.** Do not use it for real credit
approval, denial, pricing, collections, underwriting, customer treatment, or
regulatory reporting without independent validation, fairness and bias review,
calibration monitoring on real data, security/privacy review, legal/compliance
review, human oversight, and organizational approval. It is not represented as
fair, unbiased, reliably calibrated on new data, legally compliant, accurate for
individuals, or suitable for real credit approval.
