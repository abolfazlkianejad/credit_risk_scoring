import fs from 'node:fs';
import path from 'node:path';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { App } from '../../client/src/App';
import { APIHTTPError, apiClient } from '../../client/src/services/apiClient';
import { CANONICAL_SAMPLE_DEFAULT_PROBABILITY } from '../../shared/creditRiskSchema';

const REPORTS_DIR = path.resolve(process.cwd(), 'client/public/data/model-reports');

function mockReportsFetch() {
  return vi.spyOn(globalThis, 'fetch').mockImplementation(async (input) => {
    const urlStr = String(input);
    const fileName = urlStr.split('/').pop() || '';
    const filePath = path.join(REPORTS_DIR, fileName);
    if (fs.existsSync(filePath)) {
      return new Response(fs.readFileSync(filePath, 'utf-8'), { status: 200 });
    }
    return new Response('Not Found', { status: 404 });
  });
}

describe('App Mode Switching, Navigation, and Dynamic Threshold Loading', () => {
  beforeEach(() => {
    vi.restoreAllMocks();
  });

  it('handles UNAVAILABLE state without silent fallback and distinguishes canonical vs custom DEMO inputs', async () => {
    const fetchSpy = mockReportsFetch();
    vi.spyOn(apiClient, 'getStatus').mockResolvedValue({
      mode: 'UNAVAILABLE',
      fastapi_configured: false,
      fastapi_reachable: false,
      model_loaded: false,
      model_artifact_available: false,
      decision_threshold: 0.3,
      threshold_source: 'canonical_report',
      project_version: '0.1.0',
      message: 'API_BASE_URL is unset.',
    });
    vi.spyOn(apiClient, 'checkHealth').mockResolvedValue({
      status: 'degraded',
      api_status: 'proxy_unconfigured',
      model_loaded: false,
      model_artifact_available: false,
      project_version: '0.1.0',
    });
    const predictSpy = vi.spyOn(apiClient, 'predict');
    const demoSpy = vi
      .spyOn(apiClient, 'demoPredict')
      .mockResolvedValueOnce({
        default_probability: CANONICAL_SAMPLE_DEFAULT_PROBABILITY,
        risk_level: 'LOW_RISK',
        decision_threshold: 0.3,
        is_demo: true,
        demo_mode_type: 'canonical_sample',
        demo_notice: 'Canonical repository sample output.',
      })
      .mockResolvedValueOnce({
        default_probability: null,
        risk_level: null,
        decision_threshold: 0.3,
        is_demo: true,
        demo_mode_type: 'non_predictive_preview',
        demo_notice: 'Custom inputs cannot be scored without LIVE FastAPI.',
      });

    render(<App />);

    expect(await screen.findByText(/Live FastAPI Inference Unavailable/i)).toBeInTheDocument();
    expect(screen.getByText('0.7883')).toBeInTheDocument();

    // Navigate to Credit Assessment while UNAVAILABLE -> Predict button is disabled
    fireEvent.click(screen.getByRole('button', { name: 'Credit Assessment' }));
    expect(screen.getByRole('button', { name: /Predict Credit Risk/i })).toBeDisabled();

    // Explicitly switch to DEMO mode and run canonical sample preview
    fireEvent.click(screen.getByRole('button', { name: /Use Demo Mode/i }));
    const demoBtn = await screen.findByRole('button', { name: /Run Demo Preview/i });
    expect(demoBtn).toBeEnabled();
    fireEvent.click(demoBtn);

    await waitFor(() => {
      expect(demoSpy).toHaveBeenCalledTimes(1);
    });
    expect(await screen.findByText('16.34%')).toBeInTheDocument();

    // Modify loan amount -> custom DEMO input returns non-predictive preview without scoring
    fireEvent.change(screen.getByLabelText(/Loan Amount/i, { selector: 'input' }), {
      target: { value: '24000' },
    });
    fireEvent.click(screen.getByRole('button', { name: /Run Demo Preview/i }));

    expect(await screen.findByText('Requires LIVE API')).toBeInTheDocument();
    expect(screen.getByText('Not Scored')).toBeInTheDocument();
    expect(predictSpy).not.toHaveBeenCalled();

    // Check Prediction History recorded both DEMO entries distinctly
    fireEvent.click(screen.getByRole('button', { name: 'Prediction History' }));
    expect(await screen.findByText('Session Assessments (2 of 2)')).toBeInTheDocument();
    expect(screen.getByText('DEMO · Canonical Sample')).toBeInTheDocument();
    expect(screen.getByText('DEMO · Preview')).toBeInTheDocument();

    fetchSpy.mockRestore();
  });

  it('uses LIVE /predict without falling back to DEMO when LIVE prediction fails', async () => {
    const fetchSpy = mockReportsFetch();
    vi.spyOn(apiClient, 'getStatus').mockResolvedValue({
      mode: 'LIVE',
      fastapi_configured: true,
      fastapi_reachable: true,
      model_loaded: true,
      model_artifact_available: true,
      decision_threshold: 0.35,
      threshold_source: 'live_backend',
      project_version: '0.1.0',
      message: 'Connected',
    });
    vi.spyOn(apiClient, 'checkHealth').mockResolvedValue({
      status: 'healthy',
      api_status: 'online',
      model_loaded: true,
      model_artifact_available: true,
      project_version: '0.1.0',
    });
    vi.spyOn(apiClient, 'getModelInfo').mockResolvedValue({
      model_type: 'LogisticRegression',
      project_version: '0.1.0',
      raw_feature_count: 11,
      processed_feature_count: 28,
      decision_threshold: 0.35,
    });
    const demoSpy = vi.spyOn(apiClient, 'demoPredict');
    const predictSpy = vi
      .spyOn(apiClient, 'predict')
      .mockResolvedValueOnce({
        default_probability: 0.44,
        risk_level: 'HIGH_RISK',
        decision_threshold: 0.35,
      })
      .mockRejectedValueOnce(new APIHTTPError('Model not ready', 503));

    render(<App />);

    expect(await screen.findByText('0.35')).toBeInTheDocument();

    // Navigate to Credit Assessment and run LIVE prediction
    fireEvent.click(screen.getByRole('button', { name: 'Credit Assessment' }));
    fireEvent.click(await screen.findByRole('button', { name: /Predict Credit Risk/i }));

    expect(await screen.findByText('44.00%')).toBeInTheDocument();
    expect(screen.getByText('LIVE FastAPI Response')).toBeInTheDocument();
    expect(demoSpy).not.toHaveBeenCalled();

    // Second LIVE prediction fails with 503 -> displays error, does NOT silently fall back to DEMO
    fireEvent.click(screen.getByRole('button', { name: /Predict Credit Risk/i }));
    expect(await screen.findByText('Prediction Request Failed')).toBeInTheDocument();
    expect(demoSpy).not.toHaveBeenCalled();
    expect(predictSpy).toHaveBeenCalledTimes(2);

    // Check Threshold Analysis & System Status reflect live threshold 0.35
    fireEvent.click(screen.getByRole('button', { name: 'Threshold Analysis' }));
    expect(await screen.findByText('Live Backend Authoritative')).toBeInTheDocument();
    expect(screen.getAllByText('0.35').length).toBeGreaterThan(0);

    fireEvent.click(screen.getByRole('button', { name: 'System Status' }));
    expect(await screen.findByText('System Diagnostics & Status')).toBeInTheDocument();
    expect(screen.getByText('live_backend')).toBeInTheDocument();

    fetchSpy.mockRestore();
  });
});
