import { useMemo, useState } from 'react';
import type * as PlotlyTypes from 'plotly.js';
import { AlertTriangle } from 'lucide-react';
import type { CalibrationBin, CanonicalReportsBundle } from '../services/reportsClient';
import { PlotlyChart } from '../components/PlotlyChart';
import { Card, CardHeader, MetricCard } from '../components/ui/Card';
import { DataTable, type TableColumn } from '../components/ui/DataTable';
import { ErrorState, LoadingState } from '../components/ui/States';

interface CalibrationPageProps {
  reports: CanonicalReportsBundle | null;
  loading: boolean;
  error: string | null;
  onRetry: () => void;
}

type CalibrationDatasetView = 'training_oof' | 'final_test';

export function CalibrationPage({
  reports,
  loading,
  error,
  onRetry,
}: CalibrationPageProps) {
  const [datasetView, setDatasetView] = useState<CalibrationDatasetView>('training_oof');

  const activeCalibrationData = useMemo(() => {
    if (!reports) return null;
    if (datasetView === 'final_test') {
      const calProb = reports.finalEvaluation.calibrated.at_selected_threshold.probability;
      const uncalProb = reports.finalEvaluation.uncalibrated.at_selected_threshold.probability;
      const calBins = reports.finalEvaluation.calibrated.at_selected_threshold.curves.calibration.bins;
      const uncalBins =
        reports.finalEvaluation.uncalibrated.at_selected_threshold.curves.calibration.bins;
      return {
        label: 'Held-Out Final Test Split (3,000 samples)',
        raw: uncalProb,
        calibrated: calProb,
        rawBins: uncalBins,
        calibratedBins: calBins,
      };
    }

    return {
      label: `Training Out-of-Fold (${reports.calibrationTraining.n_samples.toLocaleString()} samples)`,
      raw: reports.calibrationTraining.uncalibrated.probability,
      calibrated: reports.calibrationTraining.calibrated.probability,
      rawBins: reports.calibrationTraining.uncalibrated.curves.calibration.bins,
      calibratedBins: reports.calibrationTraining.calibrated.curves.calibration.bins,
    };
  }, [reports, datasetView]);

  const metricsComparisonChart = useMemo((): {
    data: PlotlyTypes.Data[];
    layout: Partial<PlotlyTypes.Layout>;
  } => {
    if (!activeCalibrationData) return { data: [], layout: {} };
    const { raw, calibrated } = activeCalibrationData;
    const labels = ['Expected Calibration Error (ECE)', 'Brier Score', 'Log Loss'];

    return {
      data: [
        {
          type: 'bar',
          name: 'Uncalibrated (Raw)',
          x: labels,
          y: [raw.expected_calibration_error, raw.brier_score, raw.log_loss],
          marker: { color: '#94A3B8' },
          hovertemplate: '%{x}: %{y:.4f}<extra></extra>',
        },
        {
          type: 'bar',
          name: 'Platt Calibrated',
          x: labels,
          y: [
            calibrated.expected_calibration_error,
            calibrated.brier_score,
            calibrated.log_loss,
          ],
          marker: { color: '#1D4ED8' },
          hovertemplate: '%{x}: %{y:.4f}<extra></extra>',
        },
      ],
      layout: {
        title: { text: 'Probability Calibration Error Reduction (Lower is Better)', font: { size: 14 } },
        barmode: 'group',
        height: 340,
        margin: { l: 54, r: 24, t: 54, b: 64 },
        yaxis: { title: { text: 'Error / Loss' }, gridcolor: '#E2E8F0' },
        legend: { orientation: 'h', y: -0.22 },
      },
    };
  }, [activeCalibrationData]);

  const reliabilityChart = useMemo((): {
    data: PlotlyTypes.Data[];
    layout: Partial<PlotlyTypes.Layout>;
  } => {
    if (!activeCalibrationData || activeCalibrationData.calibratedBins.length === 0) {
      return { data: [], layout: {} };
    }
    const { rawBins, calibratedBins } = activeCalibrationData;

    return {
      data: [
        {
          type: 'scatter',
          mode: 'lines',
          name: 'Perfect Calibration (y = x)',
          x: [0, 1],
          y: [0, 1],
          line: { color: '#64748B', dash: 'dash', width: 1.5 },
          hoverinfo: 'skip',
        },
        {
          type: 'scatter',
          mode: 'lines+markers',
          name: 'Uncalibrated',
          x: rawBins.map((b) => b.mean_predicted),
          y: rawBins.map((b) => b.fraction_positive),
          line: { color: '#B45309', width: 2 },
          marker: { size: 7 },
          hovertemplate: 'Predicted: %{x:.3f}<br>Observed Default Rate: %{y:.3f}<extra></extra>',
        },
        {
          type: 'scatter',
          mode: 'lines+markers',
          name: 'Platt Calibrated',
          x: calibratedBins.map((b) => b.mean_predicted),
          y: calibratedBins.map((b) => b.fraction_positive),
          line: { color: '#1D4ED8', width: 3 },
          marker: { size: 8 },
          hovertemplate: 'Predicted: %{x:.3f}<br>Observed Default Rate: %{y:.3f}<extra></extra>',
        },
      ],
      layout: {
        title: { text: '10-Bin Reliability Diagram (Predicted vs. Observed Default Rate)', font: { size: 14 } },
        height: 340,
        margin: { l: 54, r: 24, t: 54, b: 64 },
        xaxis: { title: { text: 'Mean Predicted Probability' }, range: [0, 1], gridcolor: '#E2E8F0' },
        yaxis: { title: { text: 'Observed Fraction of Defaults' }, range: [0, 1], gridcolor: '#E2E8F0' },
        legend: { orientation: 'h', y: -0.22 },
      },
    };
  }, [activeCalibrationData]);

  if (loading) return <LoadingState message="Loading calibration reports..." />;
  if (error) return <ErrorState message={error} onRetry={onRetry} />;
  if (!reports || !activeCalibrationData) return null;

  const { calibrationTraining } = reports;
  const { raw, calibrated, calibratedBins } = activeCalibrationData;

  const binColumns: TableColumn<CalibrationBin>[] = [
    { key: 'bin', header: 'Bin', render: (b) => `${b.lower.toFixed(1)}–${b.upper.toFixed(1)}` },
    { key: 'count', header: 'Samples', align: 'right', render: (b) => b.count.toLocaleString() },
    {
      key: 'mean_pred',
      header: 'Mean Predicted',
      align: 'right',
      render: (b) => b.mean_predicted.toFixed(4),
    },
    {
      key: 'frac_pos',
      header: 'Observed Default Rate',
      align: 'right',
      render: (b) => b.fraction_positive.toFixed(4),
    },
    {
      key: 'gap',
      header: 'Absolute Gap',
      align: 'right',
      render: (b) => b.absolute_gap.toFixed(4),
    },
  ];

  return (
    <div className="space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-slate-900">
            Probability Calibration
          </h1>
          <p className="text-sm text-slate-600 mt-1">
            Before/after Platt Scaling calibration diagnostics from{' '}
            <code className="text-xs">calibration_training.json</code> and{' '}
            <code className="text-xs">final_model_evaluation.json</code>.
          </p>
        </div>

        <div
          className="inline-flex items-center gap-1 rounded-lg bg-slate-100 p-1 border border-slate-200 self-start"
          role="group"
          aria-label="Calibration evaluation split"
        >
          <button
            type="button"
            onClick={() => setDatasetView('training_oof')}
            className={`px-3 py-1.5 text-xs font-medium rounded-md whitespace-nowrap cursor-pointer transition-colors ${
              datasetView === 'training_oof'
                ? 'bg-white text-slate-900 shadow-sm'
                : 'text-slate-600 hover:text-slate-900'
            }`}
          >
            Training OOF (12,000)
          </button>
          <button
            type="button"
            onClick={() => setDatasetView('final_test')}
            className={`px-3 py-1.5 text-xs font-medium rounded-md whitespace-nowrap cursor-pointer transition-colors ${
              datasetView === 'final_test'
                ? 'bg-white text-slate-900 shadow-sm'
                : 'text-slate-600 hover:text-slate-900'
            }`}
          >
            Final Test Split (3,000)
          </button>
        </div>
      </div>

      {/* Before / After Metrics */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <MetricCard
          label="Calibration Method"
          value="Platt Scaling"
          tone="accent"
          detail={`Fitted on ${calibrationTraining.calibrator.n_fit_samples.toLocaleString()} OOF samples`}
        />
        <MetricCard
          label="Expected Calibration Error (ECE)"
          value={`${raw.expected_calibration_error.toFixed(4)} → ${calibrated.expected_calibration_error.toFixed(4)}`}
          tone="low"
          detail="Raw → Calibrated (10 uniform bins)"
        />
        <MetricCard
          label="Brier Score"
          value={`${raw.brier_score.toFixed(4)} → ${calibrated.brier_score.toFixed(4)}`}
          tone="low"
          detail="Raw → Calibrated mean squared error"
        />
        <MetricCard
          label="Log Loss"
          value={`${raw.log_loss.toFixed(4)} → ${calibrated.log_loss.toFixed(4)}`}
          tone="low"
          detail="Raw → Calibrated cross-entropy"
        />
      </div>

      {/* Charts */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <Card className="p-4">
          <PlotlyChart
            data={reliabilityChart.data}
            layout={reliabilityChart.layout}
            minHeight={340}
            ariaLabel="10-bin reliability diagram comparing uncalibrated and Platt calibrated predictions"
          />
        </Card>

        <Card className="p-4">
          <PlotlyChart
            data={metricsComparisonChart.data}
            layout={metricsComparisonChart.layout}
            minHeight={340}
            ariaLabel="Bar chart comparing raw and calibrated ECE, Brier score, and Log Loss"
          />
        </Card>
      </div>

      {/* Platt Scaling Explanation + Metadata + Warning */}
      <Card>
        <CardHeader
          title="Platt Scaling Methodology & Metadata"
          subtitle={activeCalibrationData.label}
        />
        <div className="p-5 space-y-4">
          <p className="text-sm text-slate-700 leading-relaxed">
            <strong>What Platt Scaling does:</strong> Platt Scaling fits a one-dimensional logistic
            regression calibrator over out-of-fold (OOF) model log-odds during training (fitted
            slope{' '}
            <code className="font-mono text-xs">{calibrationTraining.calibrator.slope.toFixed(4)}</code>
            , intercept{' '}
            <code className="font-mono text-xs">
              {calibrationTraining.calibrator.intercept.toFixed(4)}
            </code>
            ). Because it applies a strictly monotonic transformation, it aligns predicted default
            probabilities with observed empirical frequencies (reducing ECE, Brier Score, and Log
            Loss) while preserving rank ordering metrics such as ROC-AUC.
          </p>

          <div className="rounded-lg border border-[#FDE68A] bg-[#FFFBEB] p-4 flex items-start gap-3 text-sm text-[#78350F]">
            <AlertTriangle className="w-5 h-5 text-[#B45309] shrink-0 mt-0.5" aria-hidden="true" />
            <div className="leading-relaxed">
              <span className="font-semibold text-[#92400E]">Synthetic Dataset Boundary:</span>{' '}
              Calibration quality measured on this synthetic dataset does not establish calibration
              quality on real banking populations. Portfolio drift, macroeconomic shifts, and
              underwriting policy changes require ongoing out-of-time monitoring and recalibration.
            </div>
          </div>
        </div>
      </Card>

      {/* Reliability Bins Table */}
      <Card>
        <CardHeader
          title="Calibrated 10-Bin Reliability Breakdown"
          subtitle={`Bin-level mean predicted probability vs. observed default frequency (${activeCalibrationData.label}).`}
        />
        <DataTable columns={binColumns} rows={calibratedBins} rowKey={(b) => String(b.bin)} />
      </Card>
    </div>
  );
}
