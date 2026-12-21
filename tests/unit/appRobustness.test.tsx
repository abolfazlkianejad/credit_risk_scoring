import fs from 'node:fs';
import path from 'node:path';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { App } from '../../client/src/App';
import { apiClient } from '../../client/src/services/apiClient';

const REPORTS_DIR = path.resolve(process.cwd(), 'client/public/data/model-reports');

function mockReportsFetch() {
  return vi.spyOn(globalThis, 'fetch').mockImplementation(async (input) => {
    const fileName = String(input).split('/').pop() || '';
    const filePath = path.join(REPORTS_DIR, fileName);
    if (fs.existsSync(filePath)) {
      return new Response(fs.readFileSync(filePath, 'utf-8'), { status: 200 });
    }
    return new Response('Not Found', { status: 404 });
  });
}

function mockLiveBackend() {
  vi.spyOn(apiClient, 'getStatus').mockResolvedValue({
    mode: 'LIVE',
    fastapi_configured: true,
    fastapi_reachable: true,
    model_loaded: true,
    model_artifact_available: true,
    decision_threshold: 0.3,
    threshold_source: 'live_backend',
    project_version: '0.1.0',
    message: 'Connected to live backend.',
  });
  vi.spyOn(apiClient, 'checkHealth').mockResolvedValue({
    status: 'healthy',
    api_status: 'available',
    model_loaded: true,
    model_artifact_available: true,
    project_version: '0.1.0',
  });
  vi.spyOn(apiClient, 'getModelInfo').mockResolvedValue({
    model_type: 'LogisticRegression',
    project_version: '0.1.0',
    raw_feature_count: 11,
    processed_feature_count: 28,
    decision_threshold: 0.3,
  });
}

describe('App robustness', () => {
  beforeEach(() => {
    vi.restoreAllMocks();
  });

  it('prevents duplicate prediction submissions while a request is pending', async () => {
    mockReportsFetch();
    mockLiveBackend();

    let release: ((value: unknown) => void) | undefined;
    const predictSpy = vi.spyOn(apiClient, 'predict').mockImplementation(
      () =>
        new Promise<unknown>((resolve) => {
          release = resolve;
        }) as Promise<never>
    );

    render(<App />);

    await waitFor(() => {
      expect(screen.getAllByText('LIVE').length).toBeGreaterThan(0);
    });

    fireEvent.click(screen.getByRole('button', { name: 'Credit Assessment' }));
    const submit = await screen.findByRole('button', { name: /Predict Credit Risk/i });
    const form = submit.closest('form');
    expect(form).not.toBeNull();

    fireEvent.submit(form!);
    fireEvent.submit(form!);

    expect(predictSpy).toHaveBeenCalledTimes(1);
    expect(submit).toBeDisabled();

    release?.({
      default_probability: 0.1633979039,
      risk_level: 'LOW_RISK',
      decision_threshold: 0.3,
    });
  });

  it('clears polling resources on unmount without invoking stale status updates', async () => {
    mockReportsFetch();
    const statusSpy = vi.spyOn(apiClient, 'getStatus').mockResolvedValue({
      mode: 'UNAVAILABLE',
      fastapi_configured: false,
      fastapi_reachable: false,
      model_loaded: false,
      model_artifact_available: false,
      decision_threshold: 0.3,
      threshold_source: 'canonical_report',
      project_version: '0.1.0',
      message: 'Offline.',
    });
    vi.spyOn(apiClient, 'checkHealth').mockRejectedValue(new Error('offline'));

    const clearIntervalSpy = vi.spyOn(window, 'clearInterval');
    const { unmount } = render(<App />);

    await waitFor(() => expect(statusSpy).toHaveBeenCalled());
    unmount();

    expect(clearIntervalSpy).toHaveBeenCalled();
    clearIntervalSpy.mockRestore();
  });
});
