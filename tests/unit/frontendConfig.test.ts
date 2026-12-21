import { afterEach, describe, expect, it, vi } from 'vitest';
import { friendlyStatusMessage } from '../../client/src/services/apiClient';
import {
  getApiBaseUrl,
  getReportsBasePath,
  getRequestTimeoutMs,
  getStatusPollIntervalMs,
} from '../../client/src/services/config';

afterEach(() => {
  vi.unstubAllEnvs();
});

describe('public frontend configuration', () => {
  it('accepts valid HTTPS BFF URLs and rejects unsafe or local values', () => {
    vi.stubEnv('VITE_API_BASE_URL', 'https://api.example.com/credit-risk/');
    expect(getApiBaseUrl()).toBe('https://api.example.com/credit-risk');

    vi.stubEnv('VITE_API_BASE_URL', 'file:///etc/passwd');
    expect(getApiBaseUrl()).toBe('');

    vi.stubEnv('VITE_API_BASE_URL', 'javascript:alert(1)');
    expect(getApiBaseUrl()).toBe('');

    vi.stubEnv('VITE_API_BASE_URL', '');
    expect(getApiBaseUrl()).toBe('');
  });

  it('applies bounded timeouts and gentle polling intervals', () => {
    vi.stubEnv('VITE_REQUEST_TIMEOUT_SECONDS', '2');
    expect(getRequestTimeoutMs()).toBe(2000);

    vi.stubEnv('VITE_REQUEST_TIMEOUT_SECONDS', '9999');
    expect(getRequestTimeoutMs()).toBe(120_000);

    vi.stubEnv('VITE_REQUEST_TIMEOUT_SECONDS', 'not-a-number');
    expect(getRequestTimeoutMs()).toBe(10_000);

    vi.stubEnv('VITE_STATUS_POLL_SECONDS', '1');
    expect(getStatusPollIntervalMs()).toBe(5000);

    vi.stubEnv('VITE_STATUS_POLL_SECONDS', '');
    expect(getStatusPollIntervalMs()).toBe(30_000);
  });

  it('resolves report assets from the configured Vite base path', () => {
    vi.stubEnv('VITE_REPORTS_BASE_URL', '');
    const basePath = getReportsBasePath();
    expect(basePath).toMatch(/\/data\/model-reports$/);

    vi.stubEnv('VITE_REPORTS_BASE_URL', '/credit-risk/data/model-reports/');
    expect(getReportsBasePath()).toBe('/credit-risk/data/model-reports');
  });
});

describe('safe HTTP error mapping', () => {
  it.each([
    [400, /malformed/i],
    [401, /unauthorized/i],
    [403, /denied/i],
    [422, /validation/i],
    [429, /too many/i],
    [500, /internal error/i],
    [502, /upstream/i],
    [503, /unavailable/i],
  ])('maps HTTP %i to a user-friendly message', (status, pattern) => {
    expect(friendlyStatusMessage(status)).toMatch(pattern);
  });

  it('never includes stack traces, URLs, or tokens in messages', () => {
    for (const status of [400, 401, 403, 422, 429, 500, 502, 503]) {
      const message = friendlyStatusMessage(status);
      expect(message).not.toMatch(/https?:\/\//);
      expect(message.toLowerCase()).not.toContain('token');
      expect(message).not.toContain('at Object.');
    }
  });
});
