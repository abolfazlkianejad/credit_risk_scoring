import { describe, expect, it, vi } from 'vitest';
import {
  APIConnectionError,
  APIHTTPError,
  APIResponseError,
  CreditRiskAPIClient,
} from '../../client/src/services/apiClient';
import {
  CANONICAL_SAMPLE_DEFAULT_PROBABILITY,
  SAMPLE_CUSTOMER,
  validateCustomerRequest,
} from '../../shared/creditRiskSchema';

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json' },
  });
}

describe('CreditRiskAPIClient', () => {
  it('validates getStatus, checkHealth, getModelInfo, and predict payloads', async () => {
    const fetchSpy = vi
      .spyOn(globalThis, 'fetch')
      .mockResolvedValueOnce(
        jsonResponse({
          mode: 'LIVE',
          fastapi_configured: true,
          fastapi_reachable: true,
          model_loaded: true,
          model_artifact_available: true,
          decision_threshold: 0.3,
          threshold_source: 'live_backend',
          project_version: '0.1.0',
          message: 'Connected',
        })
      )
      .mockResolvedValueOnce(
        jsonResponse({
          status: 'healthy',
          api_status: 'online',
          model_loaded: true,
          model_artifact_available: true,
          project_version: '0.1.0',
        })
      )
      .mockResolvedValueOnce(
        jsonResponse({
          model_type: 'LogisticRegression',
          project_version: '0.1.0',
          raw_feature_count: 11,
          processed_feature_count: 28,
          decision_threshold: 0.3,
        })
      )
      .mockResolvedValueOnce(
        jsonResponse({
          default_probability: CANONICAL_SAMPLE_DEFAULT_PROBABILITY,
          risk_level: 'LOW_RISK',
          decision_threshold: 0.3,
        })
      );

    const client = new CreditRiskAPIClient();

    const status = await client.getStatus();
    expect(status.mode).toBe('LIVE');
    expect(status.decision_threshold).toBe(0.3);

    const health = await client.checkHealth();
    expect(health.model_loaded).toBe(true);

    const info = await client.getModelInfo();
    expect(info.decision_threshold).toBe(0.3);

    const pred = await client.predict(SAMPLE_CUSTOMER);
    expect(pred.default_probability).toBe(CANONICAL_SAMPLE_DEFAULT_PROBABILITY);
    expect(pred.risk_level).toBe('LOW_RISK');

    fetchSpy.mockRestore();
  });

  it('validates both canonical_sample and non_predictive_preview demo responses', async () => {
    const fetchSpy = vi
      .spyOn(globalThis, 'fetch')
      .mockResolvedValueOnce(
        jsonResponse({
          default_probability: CANONICAL_SAMPLE_DEFAULT_PROBABILITY,
          risk_level: 'LOW_RISK',
          decision_threshold: 0.3,
          is_demo: true,
          demo_mode_type: 'canonical_sample',
          demo_notice: 'DEMO MODE — NOT A LIVE ML PREDICTION',
        })
      )
      .mockResolvedValueOnce(
        jsonResponse({
          default_probability: null,
          risk_level: null,
          decision_threshold: 0.3,
          is_demo: true,
          demo_mode_type: 'non_predictive_preview',
          demo_notice: 'DEMO MODE — NOT A LIVE ML PREDICTION: Custom inputs not scored.',
        })
      );

    const client = new CreditRiskAPIClient();
    const canonical = await client.demoPredict(SAMPLE_CUSTOMER);
    expect(canonical.demo_mode_type).toBe('canonical_sample');
    expect(canonical.default_probability).toBe(CANONICAL_SAMPLE_DEFAULT_PROBABILITY);

    const preview = await client.demoPredict({ ...SAMPLE_CUSTOMER, loan_amnt: 15000 });
    expect(preview.demo_mode_type).toBe('non_predictive_preview');
    expect(preview.default_probability).toBeNull();
    expect(preview.risk_level).toBeNull();

    fetchSpy.mockRestore();
  });

  it('rejects contradictory risk_level or invalid threshold responses', async () => {
    const fetchSpy = vi.spyOn(globalThis, 'fetch').mockResolvedValueOnce(
      jsonResponse({
        default_probability: 0.55,
        risk_level: 'LOW_RISK',
        decision_threshold: 0.3,
      })
    );

    const client = new CreditRiskAPIClient();
    await expect(client.predict(SAMPLE_CUSTOMER)).rejects.toThrow(APIResponseError);
    fetchSpy.mockRestore();
  });

  it('maps HTTP errors, malformed JSON, and abort rejections cleanly', async () => {
    const fetchSpy = vi
      .spyOn(globalThis, 'fetch')
      .mockResolvedValueOnce(
        jsonResponse({ error: { code: 'LIVE_BACKEND_UNAVAILABLE', message: 'Offline' } }, 503)
      )
      .mockResolvedValueOnce(new Response('not-json', { status: 200 }))
      .mockRejectedValueOnce(new DOMException('Aborted', 'AbortError'));

    const client = new CreditRiskAPIClient();
    await expect(client.predict(SAMPLE_CUSTOMER)).rejects.toThrow(APIHTTPError);
    await expect(client.getModelInfo()).rejects.toThrow(APIResponseError);
    await expect(client.getStatus()).rejects.toThrow(APIConnectionError);
    fetchSpy.mockRestore();
  });

  it('aborts hanging requests after configured timeoutMs and throws APIConnectionError', async () => {
    const fetchSpy = vi.spyOn(globalThis, 'fetch').mockImplementation((_url, init) => {
      return new Promise((_resolve, reject) => {
        const signal = init?.signal;
        signal?.addEventListener('abort', () => {
          reject(new DOMException('The operation was aborted.', 'AbortError'));
        });
      });
    });

    const client = new CreditRiskAPIClient('', 20);
    await expect(client.predict(SAMPLE_CUSTOMER)).rejects.toThrow(/timed out/i);
    fetchSpy.mockRestore();
  });
});

describe('validateCustomerRequest schema contract', () => {
  it('rejects missing required fields, extra fields, booleans, fractional integers, and invalid enums', () => {
    const missingRes = validateCustomerRequest({ person_age: 35 });
    expect(missingRes.valid).toBe(false);
    if (!missingRes.valid) {
      expect(missingRes.details.some((d) => d.type === 'missing')).toBe(true);
    }

    const badPayload = {
      ...SAMPLE_CUSTOMER,
      person_age: 35.5,
      person_income: true,
      loan_grade: 'Z',
      extra_field: 'not_allowed',
    };
    const invalidRes = validateCustomerRequest(badPayload);
    expect(invalidRes.valid).toBe(false);
    if (!invalidRes.valid) {
      expect(invalidRes.details.some((d) => d.field === 'body.extra_field')).toBe(true);
      expect(invalidRes.details.some((d) => d.field === 'body.person_age')).toBe(true);
      expect(invalidRes.details.some((d) => d.field === 'body.person_income')).toBe(true);
      expect(invalidRes.details.some((d) => d.field === 'body.loan_grade')).toBe(true);
    }
  });
});
