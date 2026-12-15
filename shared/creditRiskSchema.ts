export const PROJECT_VERSION = '0.1.0';
export const APP_TITLE = 'Credit Risk Scoring';
export const APP_API_TITLE = 'Credit Risk Scoring System API';
export const APP_SUBTITLE = 'Calibrated Credit Default Risk Analytics & Assessment';

export type AppMode = 'LIVE' | 'DEMO' | 'UNAVAILABLE';

export const PERSON_HOME_OWNERSHIP_OPTIONS = ['MORTGAGE', 'OTHER', 'OWN', 'RENT'] as const;
export type PersonHomeOwnership = (typeof PERSON_HOME_OWNERSHIP_OPTIONS)[number];

export const LOAN_INTENT_OPTIONS = [
  'DEBTCONSOLIDATION',
  'EDUCATION',
  'HOMEIMPROVEMENT',
  'MEDICAL',
  'PERSONAL',
  'VENTURE',
] as const;
export type LoanIntent = (typeof LOAN_INTENT_OPTIONS)[number];

export const LOAN_GRADE_OPTIONS = ['A', 'B', 'C', 'D', 'E', 'F'] as const;
export type LoanGrade = (typeof LOAN_GRADE_OPTIONS)[number];

export const DEFAULT_ON_FILE_OPTIONS = ['N', 'Y'] as const;
export type CreditDefaultOnFile = (typeof DEFAULT_ON_FILE_OPTIONS)[number];

export type RiskLevel = 'LOW_RISK' | 'HIGH_RISK';

export interface CustomerRiskRequest {
  person_age: number;
  person_income: number;
  person_home_ownership: PersonHomeOwnership;
  person_emp_length: number;
  loan_intent: LoanIntent;
  loan_grade: LoanGrade;
  loan_amnt: number;
  loan_int_rate: number;
  loan_percent_income: number;
  cb_person_default_on_file: CreditDefaultOnFile;
  cb_person_cred_hist_length: number;
}

export interface PredictionResponse {
  default_probability: number;
  risk_level: RiskLevel;
  decision_threshold: number;
}

export interface DemoCanonicalSampleResponse {
  default_probability: number;
  risk_level: RiskLevel;
  decision_threshold: number;
  is_demo: true;
  demo_mode_type: 'canonical_sample';
  demo_notice: string;
}

export interface DemoNonPredictivePreviewResponse {
  default_probability: null;
  risk_level: null;
  decision_threshold: number;
  is_demo: true;
  demo_mode_type: 'non_predictive_preview';
  demo_notice: string;
}

export type DemoPredictionResponse =
  | DemoCanonicalSampleResponse
  | DemoNonPredictivePreviewResponse;

export interface HealthResponse {
  status: 'healthy' | 'degraded';
  api_status: string;
  model_loaded: boolean;
  model_artifact_available: boolean;
  project_version: string;
}

export interface ModelInfoResponse {
  model_type: string;
  project_version: string;
  raw_feature_count: number;
  processed_feature_count: number;
  decision_threshold: number;
}

export interface SystemStatusResponse {
  mode: 'LIVE' | 'UNAVAILABLE';
  fastapi_configured: boolean;
  fastapi_reachable: boolean;
  model_loaded: boolean;
  model_artifact_available: boolean;
  decision_threshold: number | null;
  threshold_source: 'live_backend' | 'canonical_report' | 'unavailable';
  project_version: string;
  message: string;
}

export interface ValidationIssue {
  field: string;
  message: string;
  type: string;
}

export interface ErrorResponse {
  error: {
    code: string;
    message: string;
    details?: ValidationIssue[];
  };
}

export const NUMERICAL_FEATURE_RANGES: Record<
  | 'person_age'
  | 'person_income'
  | 'person_emp_length'
  | 'loan_amnt'
  | 'loan_int_rate'
  | 'loan_percent_income'
  | 'cb_person_cred_hist_length',
  readonly [number, number]
> = {
  person_age: [18, 120],
  person_income: [1, 10_000_000],
  person_emp_length: [0, 60],
  loan_amnt: [1, 1_000_000],
  loan_int_rate: [0.01, 100],
  loan_percent_income: [0, 10],
  cb_person_cred_hist_length: [0, 100],
};

export const INTEGER_NUMERICAL_FEATURES = new Set<string>([
  'person_age',
  'cb_person_cred_hist_length',
]);

export const CATEGORICAL_OPTIONS: Record<string, readonly string[]> = {
  person_home_ownership: PERSON_HOME_OWNERSHIP_OPTIONS,
  loan_intent: LOAN_INTENT_OPTIONS,
  loan_grade: LOAN_GRADE_OPTIONS,
  cb_person_default_on_file: DEFAULT_ON_FILE_OPTIONS,
};

export const RAW_FEATURES = [
  'person_age',
  'person_income',
  'person_home_ownership',
  'person_emp_length',
  'loan_intent',
  'loan_grade',
  'loan_amnt',
  'loan_int_rate',
  'loan_percent_income',
  'cb_person_default_on_file',
  'cb_person_cred_hist_length',
] as const;

export const FIELD_LABELS: Record<string, string> = {
  person_age: 'Applicant Age',
  person_income: 'Annual Income',
  person_emp_length: 'Employment Length',
  loan_amnt: 'Loan Amount',
  loan_int_rate: 'Annual Interest Rate',
  loan_percent_income: 'Loan Percent Income',
  cb_person_cred_hist_length: 'Credit History Length',
  person_home_ownership: 'Home Ownership',
  loan_intent: 'Loan Intent',
  loan_grade: 'Loan Grade',
  cb_person_default_on_file: 'Default on File',
};

export const FIELD_DESCRIPTIONS: Record<string, string> = {
  person_age: 'Applicant age in whole years (18–120).',
  person_income: 'Reported gross annual income in currency units (1–10,000,000).',
  person_home_ownership: 'Current residential tenure category.',
  person_emp_length: 'Years at current or most recent employer (0–60).',
  cb_person_cred_hist_length: 'Age of oldest credit line on bureau file in whole years (0–100).',
  cb_person_default_on_file: 'Whether a prior historical default is recorded on file (N/Y).',
  loan_intent: 'Primary stated purpose for requesting the loan.',
  loan_grade: 'Lender-assigned credit risk grade from A (highest quality) to F.',
  loan_amnt: 'Principal loan amount requested (1–1,000,000).',
  loan_int_rate: 'Annual percentage interest rate assigned to the loan (0.01–100).',
  loan_percent_income: 'Ratio of requested loan amount to annual income (0.00–10.00).',
};

export const SAMPLE_CUSTOMER: CustomerRiskRequest = {
  person_age: 41,
  person_income: 45500.0,
  person_home_ownership: 'OWN',
  person_emp_length: 3,
  loan_intent: 'PERSONAL',
  loan_grade: 'B',
  loan_amnt: 10000,
  loan_int_rate: 12.57,
  loan_percent_income: 0.22,
  cb_person_default_on_file: 'N',
  cb_person_cred_hist_length: 12,
};

export const CANONICAL_SAMPLE_DEFAULT_PROBABILITY = 0.1633979039;

export function isSameAsSampleCustomer(customer: CustomerRiskRequest): boolean {
  return (
    customer.person_age === SAMPLE_CUSTOMER.person_age &&
    customer.person_income === SAMPLE_CUSTOMER.person_income &&
    customer.person_home_ownership === SAMPLE_CUSTOMER.person_home_ownership &&
    customer.person_emp_length === SAMPLE_CUSTOMER.person_emp_length &&
    customer.loan_intent === SAMPLE_CUSTOMER.loan_intent &&
    customer.loan_grade === SAMPLE_CUSTOMER.loan_grade &&
    customer.loan_amnt === SAMPLE_CUSTOMER.loan_amnt &&
    customer.loan_int_rate === SAMPLE_CUSTOMER.loan_int_rate &&
    customer.loan_percent_income === SAMPLE_CUSTOMER.loan_percent_income &&
    customer.cb_person_default_on_file === SAMPLE_CUSTOMER.cb_person_default_on_file &&
    customer.cb_person_cred_hist_length === SAMPLE_CUSTOMER.cb_person_cred_hist_length
  );
}

export function validateCustomerRequest(
  rawBody: unknown
): { valid: true; data: CustomerRiskRequest } | { valid: false; details: ValidationIssue[] } {
  if (rawBody === null || typeof rawBody !== 'object' || Array.isArray(rawBody)) {
    return {
      valid: false,
      details: [
        {
          field: 'body',
          message: 'Input should be a valid JSON object.',
          type: 'model_type',
        },
      ],
    };
  }

  const record = rawBody as Record<string, unknown>;
  const details: ValidationIssue[] = [];
  const expectedSet = new Set<string>(RAW_FEATURES);

  for (const field of RAW_FEATURES) {
    if (!(field in record)) {
      details.push({
        field: `body.${field}`,
        message: 'Field required',
        type: 'missing',
      });
    }
  }

  for (const key of Object.keys(record)) {
    if (!expectedSet.has(key)) {
      details.push({
        field: `body.${key}`,
        message: 'Extra inputs are not permitted',
        type: 'extra_forbidden',
      });
    }
  }

  for (const [feature, [min, max]] of Object.entries(NUMERICAL_FEATURE_RANGES)) {
    if (!(feature in record)) continue;
    const value = record[feature];
    if (value === null || value === undefined) {
      details.push({
        field: `body.${feature}`,
        message: 'Input should be a valid number',
        type: 'float_type',
      });
      continue;
    }
    if (typeof value === 'boolean') {
      details.push({
        field: `body.${feature}`,
        message: `${feature}: boolean values are not valid numbers.`,
        type: 'value_error',
      });
      continue;
    }
    if (typeof value !== 'number') {
      details.push({
        field: `body.${feature}`,
        message: INTEGER_NUMERICAL_FEATURES.has(feature)
          ? 'Input should be a valid integer'
          : 'Input should be a valid number',
        type: INTEGER_NUMERICAL_FEATURES.has(feature) ? 'int_type' : 'float_type',
      });
      continue;
    }
    if (!Number.isFinite(value)) {
      details.push({
        field: `body.${feature}`,
        message: 'Input should be a finite number',
        type: 'finite_number',
      });
      continue;
    }
    if (INTEGER_NUMERICAL_FEATURES.has(feature) && !Number.isInteger(value)) {
      details.push({
        field: `body.${feature}`,
        message: 'Input should be a valid integer, got a number with a fractional part',
        type: 'int_from_float',
      });
      continue;
    }
    if (value < min) {
      details.push({
        field: `body.${feature}`,
        message: `Input should be greater than or equal to ${min}`,
        type: 'greater_than_equal',
      });
    } else if (value > max) {
      details.push({
        field: `body.${feature}`,
        message: `Input should be less than or equal to ${max}`,
        type: 'less_than_equal',
      });
    }
  }

  for (const [feature, options] of Object.entries(CATEGORICAL_OPTIONS)) {
    if (!(feature in record)) continue;
    const value = record[feature];
    if (typeof value !== 'string' || !options.includes(value)) {
      const formattedOptions = options.map((opt) => `'${opt}'`).join(', ');
      details.push({
        field: `body.${feature}`,
        message: `Input should be ${formattedOptions}`,
        type: 'enum',
      });
    }
  }

  if (details.length > 0) {
    return { valid: false, details };
  }

  return {
    valid: true,
    data: record as unknown as CustomerRiskRequest,
  };
}

export function validateCustomerFormFieldErrors(
  customer: CustomerRiskRequest
): Partial<Record<keyof CustomerRiskRequest, string>> {
  const fieldErrors: Partial<Record<keyof CustomerRiskRequest, string>> = {};

  for (const [field, [minimum, maximum]] of Object.entries(NUMERICAL_FEATURE_RANGES)) {
    const label = FIELD_LABELS[field] ?? field;
    const value = customer[field as keyof CustomerRiskRequest];

    if (value === null || value === undefined || (typeof value === 'number' && Number.isNaN(value))) {
      fieldErrors[field as keyof CustomerRiskRequest] = `${label} is required.`;
      continue;
    }
    if (typeof value !== 'number') {
      fieldErrors[field as keyof CustomerRiskRequest] = `${label} must be numeric.`;
      continue;
    }
    if (!Number.isFinite(value)) {
      fieldErrors[field as keyof CustomerRiskRequest] = `${label} must be a finite number.`;
      continue;
    }
    if (INTEGER_NUMERICAL_FEATURES.has(field) && !Number.isInteger(value)) {
      fieldErrors[field as keyof CustomerRiskRequest] = `${label} must be a whole integer.`;
      continue;
    }
    if (value < minimum || value > maximum) {
      fieldErrors[field as keyof CustomerRiskRequest] = `${label} must be between ${minimum} and ${maximum}.`;
    }
  }

  for (const [field, options] of Object.entries(CATEGORICAL_OPTIONS)) {
    const label = FIELD_LABELS[field] ?? field;
    const value: unknown = customer[field as keyof CustomerRiskRequest];
    if (value === null || value === undefined || value === '') {
      fieldErrors[field as keyof CustomerRiskRequest] = `${label} is required.`;
    } else if (!options.includes(String(value))) {
      fieldErrors[field as keyof CustomerRiskRequest] = `${label} has an unsupported category.`;
    }
  }

  return fieldErrors;
}

export function validateCustomerFormInput(customer: CustomerRiskRequest): string[] {
  return Object.values(validateCustomerFormFieldErrors(customer)).filter(
    (msg): msg is string => typeof msg === 'string' && msg.length > 0
  );
}
