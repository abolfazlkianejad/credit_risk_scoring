import { useMemo } from 'react';
import type * as PlotlyTypes from 'plotly.js';
import { AlertTriangle, SlidersHorizontal } from 'lucide-react';
import type { ModelInfoResponse, SystemStatusResponse } from '../../../shared/creditRiskSchema';
import type {
  CanonicalReportsBundle,
  ThresholdComparisonRow,
} from '../services/reportsClient';
import { PlotlyChart } from '../components/PlotlyChart';
import { Card, CardHeader, MetricCard } from '../components/ui/Card';
import { DataTable, type TableColumn } from '../components/ui/DataTable';
import { StatusTag } from '../components/ui/Badge';
import { ErrorState, LoadingState } from '../components/ui/States';

interface ThresholdAnalysisPageProps {
  reports: CanonicalReportsBundle | null;
  loading: boolean;
  error: string | null;
  onRetry: () => void;
  systemStatus: SystemStatusResponse | null;
  modelInfo: ModelInfoResponse | null;
}

export function ThresholdAnalysisPage({
  reports,
  loading,
  error,
  onRetry,
  systemStatus,
  modelInfo,
}: ThresholdAnalysisPageProps) {
  const activeThreshold =
    modelInfo?.decision_threshold ??
    systemStatus?.decision_threshold ??
    reports?.selectedThreshold.selected_threshold ??
    null;

  const thresholdSourceLabel =
    modelInfo?.decision_threshold !== undefined
      ? 'Live Backend (GET /api/model/info)'
      : systemStatus?.threshold_source === 'live_backend'
        ? 'Live Backend (/api/status)'
        : 'Canonical Report (selected_threshold.json)';

  const selectedRow = useMemo(() => {
    if (!reports || activeThreshold === null) return null;
    return (
      reports.thresholdComparison.find(
        (r) => Math.abs(r.threshold - activeThreshold) < 1e-6
      ) ?? null
    );
  }, [reports, activeThreshold]);

  const sweepChart = useMemo((): {
    data: PlotlyTypes.Data[];
    layout: Partial<PlotlyTypes.Layout>;
  } => {
    if (!reports || reports.thresholdComparison.length === 0) {
      return { data: [], layout: {} };
    }
    const rows = reports.thresholdComparison;
    const x = rows.map((r) => r.threshold);

    const shapes: Partial<PlotlyTypes.Shape>[] =
      activeThreshold !== null
        ? [
            {
              type: 'line',
              x0: activeThreshold,
              x1: activeThreshold,
              y0: 0,
              y1: 1,
              line: { color: '#0F172A', width: 2, dash: 'dash' },
            },
          ]
        : [];

    const annotations: Partial<PlotlyTypes.Annotations>[] =
      activeThreshold !== null
        ? [
            {
              x: activeThreshold,
              y: 0.97,
              text: `Selected (${activeThreshold.toFixed(2)})`,
              showarrow: false,
              xanchor: 'left',
              xshift: 6,
              font: { size: 11, color: '#0F172A', family: 'JetBrains Mono, monospace' },
            },
          ]
        : [];

    return {
      data: [
        {
          type: 'scatter',
          mode: 'lines+markers',
          name: 'F1 Score',
          x,
          y: rows.map((r) => r.f1),
          line: { color: '#1D4ED8', width: 3 },
          hovertemplate: 'Threshold %{x:.2f}<br>F1: %{y:.4f}<extra></extra>',
        },
        {
          type: 'scatter',
          mode: 'lines+markers',
          name: 'Precision',
          x,
          y: rows.map((r) => r.precision),
          line: { color: '#0F766E', width: 2 },
          hovertemplate: 'Threshold %{x:.2f}<br>Precision: %{y:.4f}<extra></extra>',
        },
        {
          type: 'scatter',
          mode: 'lines+markers',
          name: 'Recall',
          x,
          y: rows.map((r) => r.recall),
          line: { color: '#B45309', width: 2 },
          hovertemplate: 'Threshold %{x:.2f}<br>Recall: %{y:.4f}<extra></extra>',
        },
        {
          type: 'scatter',
          mode: 'lines+markers',
          name: 'Balanced Accuracy',
          x,
          y: rows.map((r) => r.balanced_accuracy),
          line: { color: '#64748B', width: 2, dash: 'dot' },
          hovertemplate: 'Threshold %{x:.2f}<br>Balanced Acc: %{y:.4f}<extra></extra>',
        },
      ],
      layout: {
        title: {
          text: 'Calibrated Training OOF Metric Sweep Across Thresholds (0.10–0.90)',
          font: { size: 14 },
        },
        height: 360,
        margin: { l: 54, r: 24, t: 54, b: 68 },
        xaxis: {
          title: { text: 'Decision Threshold' },
          dtick: 0.1,
          gridcolor: '#E2E8F0',
        },
        yaxis: {
          title: { text: 'Metric Value' },
          range: [0, 1.03],
          gridcolor: '#E2E8F0',
        },
        legend: { orientation: 'h', y: -0.22 },
        shapes,
        annotations,
      },
    };
  }, [reports, activeThreshold]);

  if (loading) return <LoadingState message="Loading threshold analysis data..." />;
  if (error) return <ErrorState message={error} onRetry={onRetry} />;
  if (!reports) return null;

  const { selectedThreshold, thresholdComparison } = reports;

  const columns: TableColumn<ThresholdComparisonRow>[] = [
    {
      key: 'threshold',
      header: 'Threshold',
      align: 'right',
      render: (r) => {
        const isSelected = activeThreshold !== null && Math.abs(r.threshold - activeThreshold) < 1e-6;
        return (
          <span className="inline-flex items-center gap-2">
            {isSelected && <StatusTag tone="accent" label="Selected" />}
            <span className={isSelected ? 'font-bold text-[#1D4ED8]' : ''}>
              {r.threshold.toFixed(2)}
            </span>
          </span>
        );
      },
    },
    { key: 'f1', header: 'F1 Score', align: 'right', render: (r) => r.f1.toFixed(4) },
    { key: 'precision', header: 'Precision', align: 'right', render: (r) => r.precision.toFixed(4) },
    { key: 'recall', header: 'Recall', align: 'right', render: (r) => r.recall.toFixed(4) },
    {
      key: 'balanced_accuracy',
      header: 'Balanced Acc',
      align: 'right',
      render: (r) => r.balanced_accuracy.toFixed(4),
    },
    { key: 'accuracy', header: 'Accuracy', align: 'right', render: (r) => r.accuracy.toFixed(4) },
    { key: 'fp', header: 'FP', align: 'right', render: (r) => r.false_positive.toLocaleString() },
    { key: 'fn', header: 'FN', align: 'right', render: (r) => r.false_negative.toLocaleString() },
  ];

  return (
    <div className="space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-slate-900">Threshold Analysis</h1>
          <p className="text-sm text-slate-600 mt-1">
            Operating point governance derived dynamically from backend metadata or canonical OOF
            reports.
          </p>
        </div>
        <StatusTag
          tone={modelInfo ? 'low' : 'neutral'}
          label={modelInfo ? 'Live Backend Authoritative' : 'Offline Canonical Report'}
        />
      </div>

      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <MetricCard
          label="Active Decision Threshold"
          value={activeThreshold !== null ? activeThreshold.toFixed(2) : 'Unavailable'}
          tone="accent"
          detail={thresholdSourceLabel}
        />
        <MetricCard
          label="OOF F1 at Selected Cutoff"
          value={
            selectedRow
              ? selectedRow.f1.toFixed(4)
              : Number(selectedThreshold.selected_metrics.f1 ?? 0).toFixed(4)
          }
          tone="low"
          detail={`Objective: maximize ${selectedThreshold.selection_metric.toUpperCase()}`}
        />
        <MetricCard
          label="OOF Precision / Recall"
          value={
            selectedRow
              ? `${selectedRow.precision.toFixed(4)} / ${selectedRow.recall.toFixed(4)}`
              : `${Number(selectedThreshold.selected_metrics.precision ?? 0).toFixed(4)} / ${Number(selectedThreshold.selected_metrics.recall ?? 0).toFixed(4)}`
          }
          detail="Precision vs. default capture rate"
        />
        <MetricCard
          label="OOF Balanced Accuracy"
          value={
            selectedRow
              ? selectedRow.balanced_accuracy.toFixed(4)
              : Number(selectedThreshold.selected_metrics.balanced_accuracy ?? 0).toFixed(4)
          }
          detail={`${selectedThreshold.oof_folds}-fold ${selectedThreshold.oof_strategy}`}
        />
      </div>

      {/* Threshold Sweep Chart */}
      <Card className="p-4">
        <PlotlyChart
          data={sweepChart.data}
          layout={sweepChart.layout}
          minHeight={360}
          ariaLabel="F1, precision, recall, and balanced accuracy across thresholds 0.10 to 0.90"
        />
      </Card>

      {/* Governance & Cost Caveat */}
      <Card>
        <CardHeader
          title="Threshold Governance & Cost Assumptions"
          subtitle={`Dataset: ${selectedThreshold.dataset} · Model: ${selectedThreshold.model_identifier}`}
        />
        <div className="p-5 space-y-4">
          <div className="rounded-lg border border-[#FDE68A] bg-[#FFFBEB] p-4 flex items-start gap-3 text-sm text-[#78350F]">
            <AlertTriangle className="w-5 h-5 text-[#B45309] shrink-0 mt-0.5" aria-hidden="true" />
            <div className="leading-relaxed">
              <span className="font-semibold text-[#92400E]">Policy &amp; Cost Notice:</span> The
              selected threshold was optimized solely using calibrated training out-of-fold (OOF)
              predictions under an F1-maximization rule. Maximizing F1 does not necessarily minimize
              real-world business losses, and this cutoff is not universally optimal for lending
              operations. Real underwriting policy must weigh explicit false-positive and
              false-negative costs, risk appetite, and regulatory constraints.
            </div>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 gap-4 text-sm">
            <div className="rounded-lg border border-slate-200 p-4 space-y-1.5">
              <div className="flex items-center gap-2 font-semibold text-slate-900">
                <SlidersHorizontal className="w-4 h-4 text-[#1D4ED8]" aria-hidden="true" />
                <span>Selection Rule</span>
              </div>
              <p className="text-slate-600 font-mono text-xs">{selectedThreshold.selection_rule}</p>
            </div>
            <div className="rounded-lg border border-slate-200 p-4 space-y-1.5">
              <div className="font-semibold text-slate-900">Governance Notes</div>
              <ul className="list-disc pl-4 space-y-1 text-xs text-slate-600">
                {selectedThreshold.notes.map((note) => (
                  <li key={note}>{note}</li>
                ))}
              </ul>
            </div>
          </div>
        </div>
      </Card>

      {/* Full Comparison Table */}
      <Card>
        <CardHeader
          title="Full Threshold Sweep Table (Calibrated Training OOF)"
          subtitle="All 17 evaluated probability cutoffs from 0.10 to 0.90."
        />
        <DataTable
          columns={columns}
          rows={thresholdComparison}
          rowKey={(r) => String(r.threshold)}
          highlightRow={(r) =>
            activeThreshold !== null && Math.abs(r.threshold - activeThreshold) < 1e-6
          }
        />
      </Card>
    </div>
  );
}
