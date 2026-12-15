import fs from 'node:fs';
import path from 'node:path';
import { describe, expect, it, vi } from 'vitest';
import { fireEvent, render, screen } from '@testing-library/react';
import {
  parseCrossValidationCsv,
  parseThresholdComparisonCsv,
  type CanonicalReportsBundle,
} from '../../client/src/services/reportsClient';
import { OverviewPage } from '../../client/src/pages/OverviewPage';
import { ModelPerformancePage } from '../../client/src/pages/ModelPerformancePage';
import { ThresholdAnalysisPage } from '../../client/src/pages/ThresholdAnalysisPage';
import { CalibrationPage } from '../../client/src/pages/CalibrationPage';
import { SystemStatusPage } from '../../client/src/pages/SystemStatusPage';
import { AboutProjectPage } from '../../client/src/pages/AboutProjectPage';

const REPORTS_DIR = path.resolve(process.cwd(), 'client/public/data/model-reports');

function loadReportsSync(): CanonicalReportsBundle {
  return {
    finalEvaluation: JSON.parse(
      fs.readFileSync(path.join(REPORTS_DIR, 'final_model_evaluation.json'), 'utf-8')
    ),
    calibrationTraining: JSON.parse(
      fs.readFileSync(path.join(REPORTS_DIR, 'calibration_training.json'), 'utf-8')
    ),
    selectedThreshold: JSON.parse(
      fs.readFileSync(path.join(REPORTS_DIR, 'selected_threshold.json'), 'utf-8')
    ),
    thresholdComparison: parseThresholdComparisonCsv(
      fs.readFileSync(path.join(REPORTS_DIR, 'threshold_comparison.csv'), 'utf-8')
    ),
    crossValidation: parseCrossValidationCsv(
      fs.readFileSync(path.join(REPORTS_DIR, 'cross_validation_results.csv'), 'utf-8')
    ),
    evaluationMetrics: JSON.parse(
      fs.readFileSync(path.join(REPORTS_DIR, 'evaluation_metrics.json'), 'utf-8')
    ),
  };
}

describe('Analytics, Overview, Status, and About Pages', () => {
  const reports = loadReportsSync();

  it('renders OverviewPage KPIs, synthetic notice, error retry, and navigation actions', () => {
    const onNavigate = vi.fn();
    const onEnableDemo = vi.fn();
    const onRetryReports = vi.fn();

    const { rerender } = render(
      <OverviewPage
        reports={reports}
        reportsLoading={false}
        reportsError={null}
        onRetryReports={onRetryReports}
        activeMode="UNAVAILABLE"
        systemStatus={{
          mode: 'UNAVAILABLE',
          fastapi_configured: false,
          fastapi_reachable: false,
          model_loaded: false,
          model_artifact_available: false,
          decision_threshold: 0.3,
          threshold_source: 'canonical_report',
          project_version: '0.1.0',
          message: 'API_BASE_URL is unset.',
        }}
        modelInfo={null}
        onNavigate={onNavigate}
        onEnableDemo={onEnableDemo}
      />
    );

    expect(screen.getByText('Credit Risk Overview')).toBeInTheDocument();
    expect(screen.getByText('3,000')).toBeInTheDocument();
    expect(screen.getByText('0.7883')).toBeInTheDocument();
    expect(screen.getByText('0.6496')).toBeInTheDocument();
    expect(screen.getByText('Platt Scaling Fitted')).toBeInTheDocument();

    fireEvent.click(screen.getByRole('button', { name: /Switch to Demo Mode/i }));
    expect(onEnableDemo).toHaveBeenCalledTimes(1);

    rerender(
      <OverviewPage
        reports={null}
        reportsLoading={false}
        reportsError="Failed to load reports"
        onRetryReports={onRetryReports}
        activeMode="UNAVAILABLE"
        systemStatus={null}
        modelInfo={null}
        onNavigate={onNavigate}
        onEnableDemo={onEnableDemo}
      />
    );
    expect(screen.getByText('Failed to load reports')).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: 'Retry' }));
    expect(onRetryReports).toHaveBeenCalledTimes(1);
  });

  it('renders ModelPerformancePage variants, ROC disclosure, and CV metric selection', () => {
    render(
      <ModelPerformancePage
        reports={reports}
        loading={false}
        error={null}
        onRetry={vi.fn()}
      />
    );

    expect(screen.getByText('Model Performance Analytics')).toBeInTheDocument();
    expect(
      screen.getByText(/ROC Curve Coordinates Unavailable in Static Reports/i)
    ).toBeInTheDocument();
    expect(screen.getByText('68.90%')).toBeInTheDocument();

    // Switch to Calibrated (0.50 Ref)
    fireEvent.click(screen.getByRole('button', { name: 'Calibrated (0.50 Ref)' }));
    expect(screen.getByText('74.10%')).toBeInTheDocument();

    // Switch CV metric to f1
    fireEvent.change(screen.getByLabelText('Select cross-validation metric'), {
      target: { value: 'f1' },
    });
    expect(screen.getByText(/Mean and standard deviation across 5 folds for f1/i)).toBeInTheDocument();
  });

  it('renders ThresholdAnalysisPage 17-row table, canonical 0.30 metrics, and live backend threshold override', () => {
    const { rerender } = render(
      <ThresholdAnalysisPage
        reports={reports}
        loading={false}
        error={null}
        onRetry={vi.fn()}
        systemStatus={null}
        modelInfo={null}
      />
    );

    expect(screen.getByText('Offline Canonical Report')).toBeInTheDocument();
    expect(screen.getAllByText('0.30').length).toBeGreaterThan(0);
    expect(screen.getAllByText('0.6370').length).toBeGreaterThan(0);
    expect(screen.getByText(/Maximizing F1 does not necessarily minimize/i)).toBeInTheDocument();
    // 17 data rows + 1 header row = 18 table rows
    expect(screen.getAllByRole('row')).toHaveLength(18);

    rerender(
      <ThresholdAnalysisPage
        reports={reports}
        loading={false}
        error={null}
        onRetry={vi.fn()}
        systemStatus={{
          mode: 'LIVE',
          fastapi_configured: true,
          fastapi_reachable: true,
          model_loaded: true,
          model_artifact_available: true,
          decision_threshold: 0.35,
          threshold_source: 'live_backend',
          project_version: '0.1.0',
          message: 'Connected',
        }}
        modelInfo={{
          model_type: 'LogisticRegression',
          project_version: '0.1.0',
          raw_feature_count: 11,
          processed_feature_count: 28,
          decision_threshold: 0.35,
        }}
      />
    );

    expect(screen.getByText('Live Backend Authoritative')).toBeInTheDocument();
    expect(screen.getAllByText('0.35').length).toBeGreaterThan(0);
  });

  it('renders CalibrationPage Training OOF (12,000) and Final Test Split (3,000) 10-bin reliability tables', () => {
    render(
      <CalibrationPage
        reports={reports}
        loading={false}
        error={null}
        onRetry={vi.fn()}
      />
    );

    expect(screen.getByText('Probability Calibration')).toBeInTheDocument();
    expect(screen.getByText('0.0965 → 0.0106')).toBeInTheDocument();
    expect(screen.getByText('0.1883 → 0.1780')).toBeInTheDocument();
    expect(screen.getByText('0.5568 → 0.5320')).toBeInTheDocument();
    // 10 bins + 1 header row = 11 rows
    expect(screen.getAllByRole('row')).toHaveLength(11);

    fireEvent.click(screen.getByRole('button', { name: 'Final Test Split (3,000)' }));
    expect(screen.getByText('0.0973 → 0.0180')).toBeInTheDocument();
    expect(screen.getByText('0.1853 → 0.1755')).toBeInTheDocument();
    expect(screen.getByText('0.5512 → 0.5262')).toBeInTheDocument();
  });

  it('renders SystemStatusPage for UNAVAILABLE and LIVE states and handles refresh/retry', () => {
    const onRefresh = vi.fn();
    const { rerender } = render(
      <SystemStatusPage
        activeMode="UNAVAILABLE"
        systemStatus={{
          mode: 'UNAVAILABLE',
          fastapi_configured: false,
          fastapi_reachable: false,
          model_loaded: false,
          model_artifact_available: false,
          decision_threshold: 0.3,
          threshold_source: 'canonical_report',
          project_version: '0.1.0',
          message: 'API_BASE_URL is unset.',
        }}
        healthResponse={{
          status: 'degraded',
          api_status: 'proxy_unconfigured',
          model_loaded: false,
          model_artifact_available: false,
          project_version: '0.1.0',
        }}
        modelInfo={null}
        checkingHealth={false}
        statusError=""
        lastCheckedAt="2026-12-14T10:00:00.000Z"
        onRefresh={onRefresh}
      />
    );

    expect(screen.getByText('Unset')).toBeInTheDocument();
    expect(screen.getByText('Unreachable')).toBeInTheDocument();
    expect(screen.getByText('Not Loaded')).toBeInTheDocument();
    expect(screen.getByText('canonical_report')).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: /Run Check/i }));
    expect(onRefresh).toHaveBeenCalledTimes(1);

    rerender(
      <SystemStatusPage
        activeMode="LIVE"
        systemStatus={{
          mode: 'LIVE',
          fastapi_configured: true,
          fastapi_reachable: true,
          model_loaded: true,
          model_artifact_available: true,
          decision_threshold: 0.3,
          threshold_source: 'live_backend',
          project_version: '0.1.0',
          message: 'Connected',
        }}
        healthResponse={{
          status: 'healthy',
          api_status: 'available',
          model_loaded: true,
          model_artifact_available: true,
          project_version: '0.1.0',
        }}
        modelInfo={{
          model_type: 'LogisticRegression',
          project_version: '0.1.0',
          raw_feature_count: 11,
          processed_feature_count: 28,
          decision_threshold: 0.3,
        }}
        checkingHealth={false}
        statusError="Temporary check error"
        lastCheckedAt="2026-12-14T10:05:00.000Z"
        onRefresh={onRefresh}
      />
    );

    expect(screen.getByText('Configured')).toBeInTheDocument();
    expect(screen.getByText('Reachable')).toBeInTheDocument();
    expect(screen.getByText('Loaded')).toBeInTheDocument();
    expect(screen.getByText('11 raw -> 28 processed')).toBeInTheDocument();
    expect(screen.getByText('Temporary check error')).toBeInTheDocument();
  });

  it('renders AboutProjectPage provenance and scope limitations', () => {
    render(<AboutProjectPage />);
    expect(screen.getByText('About Project')).toBeInTheDocument();
    expect(screen.getByText('b9ca8c7a51de598d4a969f740acd30008c13ee1f')).toBeInTheDocument();
    expect(screen.getByText(/Not Certified for Lending Decisions/i)).toBeInTheDocument();
  });
});
