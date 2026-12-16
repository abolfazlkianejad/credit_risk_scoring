import { describe, expect, it, vi } from 'vitest';
import request from 'supertest';
import { createBffApp } from '../../server';
import {
  CANONICAL_SAMPLE_DEFAULT_PROBABILITY,
  SAMPLE_CUSTOMER,
} from '../../shared/creditRiskSchema';

describe('Express BFF Integration Tests (Mocked Upstream FastAPI)', () => {
  it('returns UNAVAILABLE status and blocks /api/predict with 503 when API_BASE_URL is unset', async () => {
    const app = createBffApp({ apiBaseUrl: '', enableLogging: false });

    const statusRes = await request(app).get('/api/status').expect(200);
    expect(statusRes.body.mode).toBe('UNAVAILABLE');
    expect(statusRes.body.fastapi_configured).toBe(false);
    expect(statusRes.body.decision_threshold).toBe(0.3);
    expect(statusRes.body.threshold_source).toBe('canonical_report');
    expect(statusRes.headers['x-powered-by']).toBeUndefined();
    expect(statusRes.headers['x-content-type-options']).toBe('nosniff');

    const predictRes = await request(app)
      .post('/api/predict')
      .send(SAMPLE_CUSTOMER)
      .expect(503);
    expect(predictRes.body.error.code).toBe('LIVE_BACKEND_UNAVAILABLE');
  });

  it('rejects non-HTTP/HTTPS API_BASE_URL schemes safely as UNAVAILABLE', async () => {
    const mockFetch = vi.fn();
    const app = createBffApp({
      apiBaseUrl: 'file:///etc/passwd',
      fetchImpl: mockFetch as unknown as typeof fetch,
      enableLogging: false,
    });

    const statusRes = await request(app).get('/api/status').expect(200);
    expect(statusRes.body.mode).toBe('UNAVAILABLE');
    expect(statusRes.body.fastapi_configured).toBe(false);
    expect(mockFetch).not.toHaveBeenCalled();
  });

  it('forwards LIVE /api/status, /api/health, /api/model/info, and /api/predict from mocked upstream without exposing API_BASE_URL', async () => {
    const mockFetch = vi.fn(async (url: string | URL | Request) => {
      const target = String(url);
      if (target.endsWith('/health')) {
        return new Response(
          JSON.stringify({
            status: 'healthy',
            api_status: 'online',
            model_loaded: true,
            model_artifact_available: true,
            project_version: '0.1.0',
          }),
          { status: 200 }
        );
      }
      if (target.endsWith('/model/info')) {
        return new Response(
          JSON.stringify({
            model_type: 'LogisticRegression',
            project_version: '0.1.0',
            raw_feature_count: 11,
            processed_feature_count: 28,
            decision_threshold: 0.3,
          }),
          { status: 200 }
        );
      }
      if (target.endsWith('/predict')) {
        return new Response(
          JSON.stringify({
            default_probability: CANONICAL_SAMPLE_DEFAULT_PROBABILITY,
            risk_level: 'LOW_RISK',
            decision_threshold: 0.3,
          }),
          { status: 200 }
        );
      }
      return new Response('Not Found', { status: 404 });
    });

    const secretUpstreamUrl = 'https://internal-secret-fastapi.local:8443';
    const app = createBffApp({
      apiBaseUrl: secretUpstreamUrl,
      fetchImpl: mockFetch as unknown as typeof fetch,
      enableLogging: false,
    });

    const statusRes = await request(app).get('/api/status').expect(200);
    expect(statusRes.body.mode).toBe('LIVE');
    expect(statusRes.body.threshold_source).toBe('live_backend');
    expect(JSON.stringify(statusRes.body)).not.toContain(secretUpstreamUrl);

    const healthRes = await request(app).get('/api/health').expect(200);
    expect(healthRes.body.model_loaded).toBe(true);

    const infoRes = await request(app).get('/api/model/info').expect(200);
    expect(infoRes.body.decision_threshold).toBe(0.3);

    const predRes = await request(app)
      .post('/api/predict')
      .send(SAMPLE_CUSTOMER)
      .expect(200);
    expect(predRes.body).toEqual({
      default_probability: CANONICAL_SAMPLE_DEFAULT_PROBABILITY,
      risk_level: 'LOW_RISK',
      decision_threshold: 0.3,
    });
  });

  it('handles degraded FastAPI (reachable without loaded model bundle) as UNAVAILABLE and returns 503', async () => {
    const mockFetch = vi.fn(async (url: string | URL | Request) => {
      const target = String(url);
      if (target.endsWith('/health')) {
        return new Response(
          JSON.stringify({
            status: 'degraded',
            api_status: 'available',
            model_loaded: false,
            model_artifact_available: false,
            project_version: '0.1.0',
          }),
          { status: 200 }
        );
      }
      if (target.endsWith('/predict')) {
        return new Response(
          JSON.stringify({
            error: {
              code: 'MODEL_NOT_READY',
              message: 'Prediction model is not ready.',
            },
          }),
          { status: 503 }
        );
      }
      return new Response('Not Found', { status: 404 });
    });

    const app = createBffApp({
      apiBaseUrl: 'http://127.0.0.1:8000',
      fetchImpl: mockFetch as unknown as typeof fetch,
      enableLogging: false,
    });

    const statusRes = await request(app).get('/api/status').expect(200);
    expect(statusRes.body.mode).toBe('UNAVAILABLE');
    expect(statusRes.body.fastapi_reachable).toBe(true);
    expect(statusRes.body.model_loaded).toBe(false);

    const predictRes = await request(app).post('/api/predict').send(SAMPLE_CUSTOMER).expect(503);
    expect(predictRes.body.error.code).toBe('MODEL_NOT_READY');
  });

  it('handles upstream FastAPI timeouts cleanly with 503 LIVE_BACKEND_UNAVAILABLE', async () => {
    const hangingFetch = vi.fn((_url: string | URL | Request, init?: RequestInit) => {
      return new Promise<Response>((_resolve, reject) => {
        init?.signal?.addEventListener('abort', () => {
          reject(new DOMException('The operation was aborted.', 'AbortError'));
        });
      });
    });

    const app = createBffApp({
      apiBaseUrl: 'http://127.0.0.1:8000',
      requestTimeoutMs: 25,
      fetchImpl: hangingFetch as unknown as typeof fetch,
      enableLogging: false,
    });

    const statusRes = await request(app).get('/api/status').expect(200);
    expect(statusRes.body.mode).toBe('UNAVAILABLE');
    expect(statusRes.body.fastapi_reachable).toBe(false);

    const healthRes = await request(app).get('/api/health').expect(503);
    expect(healthRes.body.error.code).toBe('LIVE_BACKEND_UNAVAILABLE');

    const predictRes = await request(app).post('/api/predict').send(SAMPLE_CUSTOMER).expect(503);
    expect(predictRes.body.error.code).toBe('LIVE_BACKEND_UNAVAILABLE');
  });

  it('rejects invalid request bodies and malformed JSON with 422 VALIDATION_ERROR before hitting upstream', async () => {
    const mockFetch = vi.fn();
    const app = createBffApp({
      apiBaseUrl: 'http://127.0.0.1:9999',
      fetchImpl: mockFetch as unknown as typeof fetch,
      enableLogging: false,
    });

    const res = await request(app)
      .post('/api/predict')
      .send({ ...SAMPLE_CUSTOMER, person_age: 10, extra_field: 'bad' })
      .expect(422);

    expect(res.body.error.code).toBe('VALIDATION_ERROR');
    expect(mockFetch).not.toHaveBeenCalled();

    const malformedRes = await request(app)
      .post('/api/predict')
      .set('Content-Type', 'application/json')
      .send('{invalid-json')
      .expect(422);
    expect(malformedRes.body.error.code).toBe('VALIDATION_ERROR');
  });

  it('enforces CORS origin allowlist on /api/* and blocks disallowed cross-origin POST/OPTIONS', async () => {
    const app = createBffApp({
      apiBaseUrl: '',
      allowedOrigins: ['https://trusted.example.com'],
      enableLogging: false,
    });

    // Disallowed cross-origin preflight and POST rejected with 403
    const forbiddenOptions = await request(app)
      .options('/api/predict')
      .set('Origin', 'https://evil.example.com')
      .expect(403);
    expect(forbiddenOptions.body.error.code).toBe('CORS_ORIGIN_FORBIDDEN');

    const forbiddenPost = await request(app)
      .post('/api/demo/predict')
      .set('Origin', 'https://evil.example.com')
      .send(SAMPLE_CUSTOMER)
      .expect(403);
    expect(forbiddenPost.body.error.code).toBe('CORS_ORIGIN_FORBIDDEN');

    // Configured allowed origin succeeds and receives explicit origin header (no wildcard *)
    const allowedRes = await request(app)
      .post('/api/demo/predict')
      .set('Origin', 'https://trusted.example.com')
      .send(SAMPLE_CUSTOMER)
      .expect(200);
    expect(allowedRes.headers['access-control-allow-origin']).toBe('https://trusted.example.com');
  });

  it('returns canonical sample only for SAMPLE_CUSTOMER and non-predictive preview for custom inputs in DEMO mode', async () => {
    const app = createBffApp({ apiBaseUrl: '', enableLogging: false });

    const canonicalRes = await request(app)
      .post('/api/demo/predict')
      .send(SAMPLE_CUSTOMER)
      .expect(200);
    expect(canonicalRes.body.demo_mode_type).toBe('canonical_sample');
    expect(canonicalRes.body.default_probability).toBe(CANONICAL_SAMPLE_DEFAULT_PROBABILITY);
    expect(canonicalRes.body.risk_level).toBe('LOW_RISK');
    expect(canonicalRes.body.decision_threshold).toBe(0.3);

    const customRes = await request(app)
      .post('/api/demo/predict')
      .send({ ...SAMPLE_CUSTOMER, loan_amnt: 22000 })
      .expect(200);
    expect(customRes.body.demo_mode_type).toBe('non_predictive_preview');
    expect(customRes.body.default_probability).toBeNull();
    expect(customRes.body.risk_level).toBeNull();
    expect(customRes.body.decision_threshold).toBe(0.3);
  });

  it('adds production security headers and rate-limits repeated /api requests', async () => {
    const app = createBffApp({
      apiBaseUrl: '',
      enableLogging: false,
      rateLimitMax: 2,
      rateLimitWindowMs: 60_000,
    });
    const first = await request(app).get('/api/status').expect(200);
    expect(first.headers['x-frame-options']).toBe('DENY');
    expect(first.headers['referrer-policy']).toBe('no-referrer');
    expect(first.headers['content-security-policy']).toContain("default-src 'self'");

    await request(app).get('/api/status').expect(200);
    const limited = await request(app).get('/api/status').expect(429);
    expect(limited.body.error.code).toBe('RATE_LIMITED');
    expect(limited.headers['retry-after']).toBeDefined();
  });

  it('sends the server-side BFF token to FastAPI without exposing it to the browser', async () => {
    const healthBody = {
      status: 'healthy',
      api_status: 'available',
      model_loaded: true,
      model_artifact_available: true,
      project_version: '0.1.0',
    };
    const mockFetch = vi.fn(
      async (_url: string | URL | Request, _init?: RequestInit) =>
        new Response(JSON.stringify(healthBody), { status: 200 })
    );
    const app = createBffApp({
      apiBaseUrl: 'http://fastapi:8000',
      upstreamToken: 'super-secret-token',
      fetchImpl: mockFetch as unknown as typeof fetch,
      enableLogging: false,
    });
    await request(app).get('/api/health').expect(200);
    const callArgs = mockFetch.mock.calls[0];
    expect(callArgs).toBeDefined();
    const headers = new Headers((callArgs?.[1] as RequestInit | undefined)?.headers);
    expect(headers.get('x-bff-token')).toBe('super-secret-token');
    const root = await request(app).get('/api/status').expect(200);
    expect(JSON.stringify(root.body)).not.toContain('super-secret-token');
  });
});
