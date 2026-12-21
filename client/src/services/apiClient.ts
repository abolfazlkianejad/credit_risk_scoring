import type {
  CustomerRiskRequest,
  DemoPredictionResponse,
  HealthResponse,
  ModelInfoResponse,
  PredictionResponse,
  SystemStatusResponse,
} from '../../../shared/creditRiskSchema';
import { getApiBaseUrl, getRequestTimeoutMs } from './config';

export class APIClientError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'APIClientError';
  }
}

export class APIConnectionError extends APIClientError {
  constructor(message: string) {
    super(message);
    this.name = 'APIConnectionError';
  }
}

export class APIHTTPError extends APIClientError {
  public readonly statusCode: number;

  constructor(message: string, statusCode: number) {
    super(message);
    this.name = 'APIHTTPError';
    this.statusCode = statusCode;
  }
}

export class APIResponseError extends APIClientError {
  constructor(message: string) {
    super(message);
    this.name = 'APIResponseError';
  }
}

export function friendlyStatusMessage(status: number): string {
  switch (status) {
    case 400:
      return 'The request was malformed. Check the entered values and try again.';
    case 401:
      return 'The prediction service rejected the request as unauthorized.';
    case 403:
      return 'Access to the prediction service was denied.';
    case 404:
      return 'The requested prediction service endpoint was not found.';
    case 405:
      return 'This action is not supported by the prediction service.';
    case 408:
      return 'The prediction service took too long to respond. Please retry.';
    case 409:
      return 'The prediction service could not complete this request. Please retry.';
    case 422:
      return 'The submitted customer data failed backend validation.';
    case 429:
      return 'Too many requests were sent. Please wait a moment and retry.';
    case 500:
      return 'The prediction service encountered an internal error.';
    case 502:
      return 'The prediction service received an invalid upstream response.';
    case 503:
      return 'The prediction service is temporarily unavailable.';
    case 504:
      return 'The prediction service upstream timed out. Please retry.';
    default:
      return `The prediction service returned HTTP ${status}.`;
  }
}

function extractSafeErrorMessage(payload: unknown): string {
  if (!payload || typeof payload !== 'object') return '';
  const record = payload as Record<string, unknown>;
  const errorObj = record.error;
  if (errorObj && typeof errorObj === 'object') {
    const msg = (errorObj as Record<string, unknown>).message;
    if (typeof msg === 'string' && msg) return msg;
  }
  if (typeof record.detail === 'string' && record.detail) {
    return record.detail;
  }
  return '';
}

function validateHealthResponse(payload: unknown): HealthResponse {
  if (!payload || typeof payload !== 'object' || Array.isArray(payload)) {
    throw new APIResponseError('Credit Risk API returned an invalid health response.');
  }
  const p = payload as Record<string, unknown>;
  if (
    (p.status !== 'healthy' && p.status !== 'degraded') ||
    typeof p.api_status !== 'string' ||
    typeof p.model_loaded !== 'boolean' ||
    typeof p.model_artifact_available !== 'boolean' ||
    typeof p.project_version !== 'string'
  ) {
    throw new APIResponseError('Credit Risk API returned an invalid health response.');
  }
  return p as unknown as HealthResponse;
}

function validateSystemStatusResponse(payload: unknown): SystemStatusResponse {
  if (!payload || typeof payload !== 'object' || Array.isArray(payload)) {
    throw new APIResponseError('BFF returned an invalid system status response.');
  }
  const p = payload as Record<string, unknown>;
  if (
    (p.mode !== 'LIVE' && p.mode !== 'UNAVAILABLE') ||
    typeof p.fastapi_configured !== 'boolean' ||
    typeof p.fastapi_reachable !== 'boolean' ||
    typeof p.model_loaded !== 'boolean' ||
    typeof p.model_artifact_available !== 'boolean' ||
    (p.decision_threshold !== null && typeof p.decision_threshold !== 'number') ||
    typeof p.project_version !== 'string' ||
    typeof p.message !== 'string'
  ) {
    throw new APIResponseError('BFF returned an invalid system status response.');
  }
  return p as unknown as SystemStatusResponse;
}

function validateModelInfoResponse(payload: unknown): ModelInfoResponse {
  if (!payload || typeof payload !== 'object' || Array.isArray(payload)) {
    throw new APIResponseError('Credit Risk API returned invalid model metadata.');
  }
  const p = payload as Record<string, unknown>;
  if (
    typeof p.model_type !== 'string' ||
    typeof p.project_version !== 'string' ||
    typeof p.raw_feature_count !== 'number' ||
    typeof p.processed_feature_count !== 'number' ||
    typeof p.decision_threshold !== 'number' ||
    p.decision_threshold <= 0 ||
    p.decision_threshold >= 1
  ) {
    throw new APIResponseError('Credit Risk API returned invalid model metadata.');
  }
  return p as unknown as ModelInfoResponse;
}

function validatePredictionBase(p: Record<string, unknown>): PredictionResponse {
  const prob = p.default_probability;
  const threshold = p.decision_threshold;
  const riskLevel = p.risk_level;

  if (
    typeof prob !== 'number' ||
    !Number.isFinite(prob) ||
    prob < 0 ||
    prob > 1 ||
    typeof threshold !== 'number' ||
    !Number.isFinite(threshold) ||
    threshold <= 0 ||
    threshold >= 1 ||
    (riskLevel !== 'LOW_RISK' && riskLevel !== 'HIGH_RISK')
  ) {
    throw new APIResponseError('Credit Risk API returned an invalid prediction response.');
  }

  const expectedRisk = prob >= threshold ? 'HIGH_RISK' : 'LOW_RISK';
  if (riskLevel !== expectedRisk) {
    throw new APIResponseError('Prediction risk_level contradicts probability and threshold.');
  }

  return {
    default_probability: prob,
    risk_level: riskLevel,
    decision_threshold: threshold,
  };
}

function validatePredictionResponse(payload: unknown): PredictionResponse {
  if (!payload || typeof payload !== 'object' || Array.isArray(payload)) {
    throw new APIResponseError('Credit Risk API returned an invalid prediction response.');
  }
  const p = payload as Record<string, unknown>;
  const allowedKeys = new Set(['default_probability', 'risk_level', 'decision_threshold']);
  for (const key of Object.keys(p)) {
    if (!allowedKeys.has(key)) {
      throw new APIResponseError('Credit Risk API returned an invalid prediction response.');
    }
  }
  return validatePredictionBase(p);
}

function validateDemoPredictionResponse(payload: unknown): DemoPredictionResponse {
  if (!payload || typeof payload !== 'object' || Array.isArray(payload)) {
    throw new APIResponseError('Demo preview returned an invalid response.');
  }
  const p = payload as Record<string, unknown>;
  if (p.is_demo !== true || typeof p.demo_notice !== 'string') {
    throw new APIResponseError('Demo preview response is missing required demo disclaimer.');
  }
  if (p.demo_mode_type === 'canonical_sample') {
    const base = validatePredictionBase(p);
    return {
      ...base,
      is_demo: true,
      demo_mode_type: 'canonical_sample',
      demo_notice: p.demo_notice,
    };
  }
  if (
    p.demo_mode_type === 'non_predictive_preview' &&
    p.default_probability === null &&
    p.risk_level === null &&
    typeof p.decision_threshold === 'number' &&
    Number.isFinite(p.decision_threshold) &&
    p.decision_threshold > 0 &&
    p.decision_threshold < 1
  ) {
    return {
      default_probability: null,
      risk_level: null,
      decision_threshold: p.decision_threshold,
      is_demo: true,
      demo_mode_type: 'non_predictive_preview',
      demo_notice: p.demo_notice,
    };
  }
  throw new APIResponseError('Demo preview returned an unsupported response type.');
}

export class CreditRiskAPIClient {
  private readonly baseUrl: string;
  private readonly timeoutMs: number;

  constructor(baseUrl = getApiBaseUrl(), timeoutMs = getRequestTimeoutMs()) {
    this.baseUrl = baseUrl.replace(/\/+$/, '');
    this.timeoutMs = timeoutMs;
  }

  private async request(path: string, init?: RequestInit): Promise<unknown> {
    const controller = new AbortController();
    const timer = window.setTimeout(() => controller.abort(), this.timeoutMs);

    let response: Response;
    try {
      response = await fetch(`${this.baseUrl}${path}`, {
        ...init,
        signal: controller.signal,
      });
    } catch (err) {
      window.clearTimeout(timer);
      if (err instanceof DOMException && err.name === 'AbortError') {
        throw new APIConnectionError(
          'The Credit Risk API request timed out. Check that the backend is running and responsive.'
        );
      }
      throw new APIConnectionError('Cannot connect to the Credit Risk BFF server.');
    }
    window.clearTimeout(timer);

    let parsed: unknown;
    try {
      parsed = await response.json();
    } catch {
      if (!response.ok) {
        throw new APIHTTPError(
          friendlyStatusMessage(response.status),
          response.status
        );
      }
      throw new APIResponseError('Credit Risk API returned malformed JSON.');
    }

    if (!response.ok) {
      const serverMsg = extractSafeErrorMessage(parsed);
      const baseMessage = friendlyStatusMessage(response.status);
      const message = serverMsg ? `${baseMessage} ${serverMsg}` : baseMessage;
      throw new APIHTTPError(message, response.status);
    }

    if (!parsed || typeof parsed !== 'object') {
      throw new APIResponseError('Credit Risk API returned an invalid JSON response structure.');
    }

    return parsed;
  }

  public async getStatus(): Promise<SystemStatusResponse> {
    const payload = await this.request('/api/status');
    return validateSystemStatusResponse(payload);
  }

  public async checkHealth(): Promise<HealthResponse> {
    const payload = await this.request('/api/health');
    return validateHealthResponse(payload);
  }

  public async getModelInfo(): Promise<ModelInfoResponse> {
    const payload = await this.request('/api/model/info');
    return validateModelInfoResponse(payload);
  }

  public async predict(customerData: CustomerRiskRequest): Promise<PredictionResponse> {
    const payload = await this.request('/api/predict', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(customerData),
    });
    return validatePredictionResponse(payload);
  }

  public async demoPredict(customerData: CustomerRiskRequest): Promise<DemoPredictionResponse> {
    const payload = await this.request('/api/demo/predict', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(customerData),
    });
    return validateDemoPredictionResponse(payload);
  }
}

export const apiClient = new CreditRiskAPIClient();
