import { ArrowRight, AlertTriangle, CloudOff, FlaskConical } from 'lucide-react';
import type {
  AppMode,
  ModelInfoResponse,
  SystemStatusResponse,
} from '../../../shared/creditRiskSchema';
import type { CanonicalReportsBundle } from '../services/reportsClient';
import { Card, CardHeader, MetricCard } from '../components/ui/Card';
import { Button } from '../components/ui/Button';
import { ModeBadge, StatusTag } from '../components/ui/Badge';
import { ErrorState, LoadingState } from '../components/ui/States';
import type { NavSectionId } from '../components/layout/AppShell';

interface OverviewPageProps {
  reports: CanonicalReportsBundle | null;
  reportsLoading: boolean;
  reportsError: string | null;
  onRetryReports: () => void;
  activeMode: AppMode;
  systemStatus: SystemStatusResponse | null;
  modelInfo: ModelInfoResponse | null;
  onNavigate: (section: NavSectionId) => void;
  onEnableDemo: () => void;
}

export function OverviewPage({
  reports,
  reportsLoading,
  reportsError,
  onRetryReports,
  activeMode,
  systemStatus,
  modelInfo,
  onNavigate,
  onEnableDemo,
}: OverviewPageProps) {
  const finalEval = reports?.finalEvaluation;
  const calTrain = reports?.calibrationTraining;
  const selectedThresholdReport = reports?.selectedThreshold;

  const activeThreshold =
    modelInfo?.decision_threshold ??
    systemStatus?.decision_threshold ??
    selectedThresholdReport?.selected_threshold ??
    null;

  const thresholdSourceLabel =
    systemStatus?.threshold_source === 'live_backend'
      ? 'Live FastAPI /model/info'
      : systemStatus?.threshold_source === 'canonical_report'
        ? 'Canonical selected_threshold.json'
        : 'Unavailable';

  return (
    <div className="space-y-6">
      {/* Page Intro + Primary Action */}
      <div className="flex flex-col md:flex-row md:items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl sm:text-3xl font-bold tracking-tight text-slate-900">
            Credit Risk Overview
          </h1>
          <p className="text-sm text-slate-600 mt-1 max-w-2xl leading-relaxed">
            Experimental ML credit default risk assessment console backed by calibrated Logistic
            Regression evaluation artifacts and Express BFF proxying to Python FastAPI.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2 shrink-0">
          <ModeBadge mode={activeMode} />
          <Button variant="primary" onClick={() => onNavigate('assessment')}>
            <span>Run Assessment</span>
            <ArrowRight className="w-4 h-4" aria-hidden="true" />
          </Button>
        </div>
      </div>

      {/* Explicit Synthetic Dataset Notice */}
      <div className="rounded-xl border border-slate-200 bg-white px-5 py-4 flex items-start gap-3">
        <FlaskConical className="w-5 h-5 text-[#1D4ED8] shrink-0 mt-0.5" aria-hidden="true" />
        <div className="text-sm text-slate-700 leading-relaxed">
          <span className="font-semibold text-slate-900">Experimental Synthetic Dataset Notice:</span>{' '}
          All model metrics, calibration curves, and threshold analyses in this workspace originate
          from a synthetic 15,000-record dataset (12,000 training OOF / 3,000 held-out test split).
          Observed metrics are experimental and do not represent real-world banking portfolio
          performance or regulatory lending suitability.
        </div>
      </div>

      {/* Backend State Banner */}
      {activeMode === 'UNAVAILABLE' && (
        <div className="rounded-xl border border-[#FECACA] bg-[#FEF2F2] px-5 py-4 flex flex-col sm:flex-row sm:items-center justify-between gap-4">
          <div className="flex items-start gap-3">
            <CloudOff className="w-5 h-5 text-[#B91C1C] shrink-0 mt-0.5" aria-hidden="true" />
            <div>
              <h2 className="text-sm font-semibold text-[#991B1B]">
                Live FastAPI Inference Unavailable
              </h2>
              <p className="text-sm text-[#7F1D1D] mt-0.5 leading-relaxed">
                {systemStatus?.message ||
                  'External Python FastAPI backend is not reachable. Offline canonical analytics remain inspectable.'}
              </p>
            </div>
          </div>
          <div className="flex items-center gap-2 shrink-0">
            <Button variant="secondary" size="sm" onClick={() => onNavigate('status')}>
              Diagnostics
            </Button>
            <Button variant="primary" size="sm" onClick={onEnableDemo}>
              Switch to Demo Mode
            </Button>
          </div>
        </div>
      )}

      {activeMode === 'DEMO' && (
        <div className="rounded-xl border border-[#FDE68A] bg-[#FFFBEB] px-5 py-4 flex flex-col sm:flex-row sm:items-center justify-between gap-4">
          <div className="flex items-start gap-3">
            <AlertTriangle className="w-5 h-5 text-[#B45309] shrink-0 mt-0.5" aria-hidden="true" />
            <div>
              <h2 className="text-sm font-semibold text-[#92400E]">
                DEMO MODE — Not a Live ML Prediction
              </h2>
              <p className="text-sm text-[#78350F] mt-0.5 leading-relaxed">
                Demo Mode is active. Scoring is restricted to the documented canonical repository
                sample; custom applicant inputs require a connected LIVE FastAPI service.
              </p>
            </div>
          </div>
          <Button variant="secondary" size="sm" onClick={() => onNavigate('assessment')}>
            Open Assessment
          </Button>
        </div>
      )}

      {/* KPI Grid */}
      {reportsLoading && <LoadingState message="Loading canonical evaluation reports..." />}
      {reportsError && <ErrorState message={reportsError} onRetry={onRetryReports} />}

      {reports && finalEval && calTrain && (
        <>
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
            <MetricCard
              label="Held-Out Evaluation Records"
              value={finalEval.metadata.n_samples.toLocaleString()}
              detail={`${finalEval.metadata.n_positive.toLocaleString()} defaults · ${finalEval.metadata.n_negative.toLocaleString()} non-defaults (${(finalEval.metadata.default_rate * 100).toFixed(2)}%)`}
            />
            <MetricCard
              label="Model ROC-AUC"
              value={finalEval.roc_auc.toFixed(4)}
              tone="accent"
              detail={`Gini ${finalEval.gini_coefficient.toFixed(4)} · PR-AUC ${finalEval.pr_auc.toFixed(4)}`}
            />
            <MetricCard
              label="Calibrated Test F1 Score"
              value={finalEval.f1.toFixed(4)}
              tone="low"
              detail={`Evaluated at threshold ${finalEval.decision_threshold.toFixed(2)} (Test split)`}
            />
            <MetricCard
              label="Current Decision Threshold"
              value={activeThreshold !== null ? activeThreshold.toFixed(2) : 'Unavailable'}
              detail={`Source: ${thresholdSourceLabel}`}
              badge={
                <StatusTag
                  tone={systemStatus?.mode === 'LIVE' ? 'low' : 'neutral'}
                  label={systemStatus?.mode === 'LIVE' ? 'Live' : 'Report'}
                />
              }
            />
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
            <MetricCard
              label="Test Precision (Default)"
              value={finalEval.precision.toFixed(4)}
              detail={`TP ${finalEval.confusion_matrix.true_positive.toLocaleString()} / Predicted Positives ${(finalEval.confusion_matrix.true_positive + finalEval.confusion_matrix.false_positive).toLocaleString()}`}
            />
            <MetricCard
              label="Test Recall (Sensitivity)"
              value={finalEval.recall.toFixed(4)}
              detail={`Captured ${finalEval.confusion_matrix.true_positive.toLocaleString()} of ${finalEval.metadata.n_positive.toLocaleString()} actual defaults`}
            />
            <MetricCard
              label="Calibration Status"
              value={
                finalEval.metadata.probability_calibrated
                  ? 'Platt Scaling Fitted'
                  : 'Uncalibrated'
              }
              tone="low"
              detail={`Train OOF ECE ${calTrain.uncalibrated.probability.expected_calibration_error.toFixed(4)} -> ${calTrain.calibrated.probability.expected_calibration_error.toFixed(4)}`}
            />
            <MetricCard
              label="Backend Connectivity"
              value={systemStatus?.mode === 'LIVE' ? 'LIVE Ready' : 'UNAVAILABLE'}
              tone={systemStatus?.mode === 'LIVE' ? 'low' : 'high'}
              detail={
                systemStatus?.fastapi_configured
                  ? systemStatus.fastapi_reachable
                    ? modelInfo
                      ? `${modelInfo.model_type} · ${modelInfo.raw_feature_count} raw / ${modelInfo.processed_feature_count} processed`
                      : 'FastAPI reachable'
                    : 'Configured FastAPI unreachable'
                  : 'API_BASE_URL unset on BFF'
              }
            />
          </div>

          {/* Analytics Navigation Summary Cards */}
          <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
            <Card>
              <CardHeader
                title="Model Evaluation"
                subtitle="Held-out calibrated test metrics and CV model comparison"
                action={
                  <Button variant="ghost" size="sm" onClick={() => onNavigate('performance')}>
                    Inspect
                  </Button>
                }
              />
              <div className="px-5 py-4 text-sm text-slate-600 space-y-2">
                <div className="flex justify-between">
                  <span>Packaged Model</span>
                  <span className="font-medium text-slate-900">{finalEval.metadata.model_type}</span>
                </div>
                <div className="flex justify-between">
                  <span>Test Accuracy</span>
                  <span className="font-mono tabular-nums font-medium text-slate-900">
                    {(finalEval.accuracy * 100).toFixed(2)}%
                  </span>
                </div>
                <div className="flex justify-between">
                  <span>Test ECE (Calibrated)</span>
                  <span className="font-mono tabular-nums font-medium text-slate-900">
                    {finalEval.calibrated.at_selected_threshold.probability.expected_calibration_error.toFixed(
                      4
                    )}
                  </span>
                </div>
              </div>
            </Card>

            <Card>
              <CardHeader
                title="Threshold Governance"
                subtitle="Calibrated training OOF operating point selection"
                action={
                  <Button variant="ghost" size="sm" onClick={() => onNavigate('thresholds')}>
                    Analyze
                  </Button>
                }
              />
              <div className="px-5 py-4 text-sm text-slate-600 space-y-2">
                <div className="flex justify-between">
                  <span>Selection Metric</span>
                  <span className="font-medium text-slate-900 uppercase">
                    {selectedThresholdReport?.selection_metric ?? 'f1'}
                  </span>
                </div>
                <div className="flex justify-between">
                  <span>OOF F1 at Selected Cutoff</span>
                  <span className="font-mono tabular-nums font-medium text-slate-900">
                    {Number(selectedThresholdReport?.selected_metrics.f1 ?? 0).toFixed(4)}
                  </span>
                </div>
                <div className="flex justify-between">
                  <span>OOF Folds Evaluated</span>
                  <span className="font-mono tabular-nums font-medium text-slate-900">
                    {selectedThresholdReport?.oof_folds ?? 5} ({selectedThresholdReport?.oof_strategy})
                  </span>
                </div>
              </div>
            </Card>

            <Card>
              <CardHeader
                title="Platt Calibration"
                subtitle="12,000-sample out-of-fold probability calibration"
                action={
                  <Button variant="ghost" size="sm" onClick={() => onNavigate('calibration')}>
                    Explore
                  </Button>
                }
              />
              <div className="px-5 py-4 text-sm text-slate-600 space-y-2">
                <div className="flex justify-between">
                  <span>Train OOF Brier Score</span>
                  <span className="font-mono tabular-nums font-medium text-slate-900">
                    {calTrain.uncalibrated.probability.brier_score.toFixed(4)} →{' '}
                    {calTrain.calibrated.probability.brier_score.toFixed(4)}
                  </span>
                </div>
                <div className="flex justify-between">
                  <span>Train OOF Log Loss</span>
                  <span className="font-mono tabular-nums font-medium text-slate-900">
                    {calTrain.uncalibrated.probability.log_loss.toFixed(4)} →{' '}
                    {calTrain.calibrated.probability.log_loss.toFixed(4)}
                  </span>
                </div>
                <div className="flex justify-between">
                  <span>Platt Slope / Intercept</span>
                  <span className="font-mono tabular-nums font-medium text-slate-900">
                    {calTrain.calibrator.slope.toFixed(4)} / {calTrain.calibrator.intercept.toFixed(4)}
                  </span>
                </div>
              </div>
            </Card>
          </div>
        </>
      )}
    </div>
  );
}
