import { useMemo, useState } from 'react';
import type * as PlotlyTypes from 'plotly.js';
import { Info } from 'lucide-react';
import type { CanonicalReportsBundle } from '../services/reportsClient';
import { PlotlyChart } from '../components/PlotlyChart';
import { Card, CardHeader, MetricCard } from '../components/ui/Card';
import { DataTable, type TableColumn } from '../components/ui/DataTable';
import { ErrorState, LoadingState } from '../components/ui/States';

interface ModelPerformancePageProps {
  reports: CanonicalReportsBundle | null;
  loading: boolean;
  error: string | null;
  onRetry: () => void;
}

type EvalVariant = 'calibrated_selected' | 'calibrated_ref' | 'uncalibrated_selected';

const CV_METRIC_OPTIONS = [
  { key: 'roc_auc', label: 'ROC-AUC' },
  { key: 'pr_auc', label: 'PR-AUC' },
  { key: 'f1', label: 'F1 Score' },
  { key: 'balanced_accuracy', label: 'Balanced Accuracy' },
  { key: 'precision', label: 'Precision' },
  { key: 'recall', label: 'Recall' },
  { key: 'brier_score', label: 'Brier Score' },
  { key: 'log_loss', label: 'Log Loss' },
] as const;

export function ModelPerformancePage({
  reports,
  loading,
  error,
  onRetry,
}: ModelPerformancePageProps) {
  const [evalVariant, setEvalVariant] = useState<EvalVariant>('calibrated_selected');
  const [cvMetric, setCvMetric] = useState<string>('roc_auc');

  const snapshot = useMemo(() => {
    if (!reports) return null;
    const { finalEvaluation } = reports;
    if (evalVariant === 'calibrated_ref') {
      return finalEvaluation.calibrated.at_reference_threshold;
    }
    if (evalVariant === 'uncalibrated_selected') {
      return finalEvaluation.uncalibrated.at_selected_threshold;
    }
    return finalEvaluation.calibrated.at_selected_threshold;
  }, [reports, evalVariant]);

  const confusionData = useMemo((): {
    data: PlotlyTypes.Data[];
    layout: Partial<PlotlyTypes.Layout>;
  } => {
    if (!snapshot) return { data: [], layout: {} };
    const cm = snapshot.confusion_matrix;
    const z = [
      [cm.true_negative, cm.false_positive],
      [cm.false_negative, cm.true_positive],
    ];
    const annotations: Partial<PlotlyTypes.Annotations>[] = [
      {
        x: 'Predicted No Default',
        y: 'Actual No Default',
        text: `TN: ${cm.true_negative.toLocaleString()}`,
        showarrow: false,
        font: { color: '#FFFFFF', size: 13, family: 'JetBrains Mono, monospace' },
      },
      {
        x: 'Predicted Default',
        y: 'Actual No Default',
        text: `FP: ${cm.false_positive.toLocaleString()}`,
        showarrow: false,
        font: { color: '#0F172A', size: 13, family: 'JetBrains Mono, monospace' },
      },
      {
        x: 'Predicted No Default',
        y: 'Actual Default',
        text: `FN: ${cm.false_negative.toLocaleString()}`,
        showarrow: false,
        font: { color: '#0F172A', size: 13, family: 'JetBrains Mono, monospace' },
      },
      {
        x: 'Predicted Default',
        y: 'Actual Default',
        text: `TP: ${cm.true_positive.toLocaleString()}`,
        showarrow: false,
        font: { color: '#FFFFFF', size: 13, family: 'JetBrains Mono, monospace' },
      },
    ];

    return {
      data: [
        {
          type: 'heatmap',
          z,
          x: ['Predicted No Default', 'Predicted Default'],
          y: ['Actual No Default', 'Actual Default'],
          colorscale: [
            [0, '#EFF6FF'],
            [0.5, '#93C5FD'],
            [1, '#1D4ED8'],
          ],
          showscale: true,
          hovertemplate: '%{y} / %{x}: %{z}<extra></extra>',
        },
      ],
      layout: {
        title: {
          text: `Test Confusion Matrix (Threshold ${snapshot.threshold.toFixed(2)})`,
          font: { size: 14 },
        },
        height: 330,
        margin: { l: 130, r: 24, t: 54, b: 54 },
        yaxis: { autorange: 'reversed' },
        annotations,
      },
    };
  }, [snapshot]);

  const cvRowsForMetric = useMemo(() => {
    if (!reports) return [];
    return reports.crossValidation.filter((row) => row.Metric === cvMetric);
  }, [reports, cvMetric]);

  const cvChart = useMemo((): {
    data: PlotlyTypes.Data[];
    layout: Partial<PlotlyTypes.Layout>;
  } => {
    if (cvRowsForMetric.length === 0) return { data: [], layout: {} };
    const metricLabel =
      CV_METRIC_OPTIONS.find((opt) => opt.key === cvMetric)?.label ?? cvMetric.toUpperCase();

    return {
      data: [
        {
          type: 'bar',
          name: metricLabel,
          x: cvRowsForMetric.map((r) => r.Model),
          y: cvRowsForMetric.map((r) => r.Mean),
          error_y: {
            type: 'data',
            array: cvRowsForMetric.map((r) => r.Std),
            visible: true,
            color: '#475569',
          },
          marker: {
            color: cvRowsForMetric.map((r) =>
              r.Model === 'Logistic Regression' ? '#1D4ED8' : '#64748B'
            ),
          },
          hovertemplate: '%{x}<br>Mean: %{y:.4f}<extra></extra>',
        },
      ],
      layout: {
        title: {
          text: `5-Fold Stratified CV Comparison (${metricLabel})`,
          font: { size: 14 },
        },
        height: 330,
        margin: { l: 56, r: 24, t: 54, b: 84 },
        xaxis: { title: { text: 'Candidate Model' }, tickangle: -20 },
        yaxis: { title: { text: metricLabel }, gridcolor: '#E2E8F0' },
        showlegend: false,
      },
    };
  }, [cvRowsForMetric, cvMetric]);

  const prfComparisonChart = useMemo((): {
    data: PlotlyTypes.Data[];
    layout: Partial<PlotlyTypes.Layout>;
  } => {
    if (!reports) return { data: [], layout: {} };
    const baseline = reports.evaluationMetrics.baseline_logistic_regression;
    const lgbm = reports.evaluationMetrics.challenger_lightgbm;
    const calibratedTest = reports.finalEvaluation.calibrated.at_selected_threshold.classification;

    const categories = ['Precision', 'Recall', 'F1 Score'];
    return {
      data: [
        {
          type: 'bar',
          name: `Calibrated Logistic Regression (t=${calibratedTest.threshold.toFixed(2)})`,
          x: categories,
          y: [calibratedTest.precision, calibratedTest.recall, calibratedTest.f1],
          marker: { color: '#1D4ED8' },
          hovertemplate: '%{x}: %{y:.4f}<extra></extra>',
        },
        {
          type: 'bar',
          name: 'Baseline Logistic Regression (evaluation_metrics.json)',
          x: categories,
          y: [baseline.precision_default, baseline.recall_default, baseline.f1_default],
          marker: { color: '#0F766E' },
          hovertemplate: '%{x}: %{y:.4f}<extra></extra>',
        },
        {
          type: 'bar',
          name: 'Challenger LightGBM (evaluation_metrics.json)',
          x: categories,
          y: [lgbm.precision_default, lgbm.recall_default, lgbm.f1_default],
          marker: { color: '#64748B' },
          hovertemplate: '%{x}: %{y:.4f}<extra></extra>',
        },
      ],
      layout: {
        title: { text: 'Precision / Recall / F1 Comparison Across Reports', font: { size: 14 } },
        barmode: 'group',
        height: 340,
        margin: { l: 54, r: 24, t: 54, b: 64 },
        yaxis: { title: { text: 'Score' }, range: [0, 1], gridcolor: '#E2E8F0' },
        xaxis: { title: { text: 'Classification Metric' } },
        legend: { orientation: 'h', y: -0.22 },
      },
    };
  }, [reports]);

  if (loading) return <LoadingState message="Loading model evaluation reports..." />;
  if (error) return <ErrorState message={error} onRetry={onRetry} />;
  if (!reports || !snapshot) return null;

  const { finalEvaluation } = reports;

  interface ClassificationRow {
    label: string;
    precision: number;
    recall: number;
    f1: number;
    support: number;
  }

  const reportEntries: ClassificationRow[] = [];
  const rawClassReport =
    evalVariant === 'calibrated_ref'
      ? (finalEvaluation.calibrated.at_reference_threshold as unknown as {
          classification_report?: Record<string, unknown>;
        }).classification_report
      : evalVariant === 'uncalibrated_selected'
        ? (finalEvaluation.uncalibrated.at_selected_threshold as unknown as {
            classification_report?: Record<string, unknown>;
          }).classification_report
        : finalEvaluation.classification_report;

  if (rawClassReport) {
    for (const key of ['no_default', 'default', 'macro avg', 'weighted avg']) {
      const entry = rawClassReport[key];
      if (entry && typeof entry === 'object') {
        const typed = entry as {
          precision: number;
          recall: number;
          'f1-score': number;
          support: number;
        };
        reportEntries.push({
          label: key,
          precision: typed.precision,
          recall: typed.recall,
          f1: typed['f1-score'],
          support: typed.support,
        });
      }
    }
  }

  const classColumns: TableColumn<ClassificationRow>[] = [
    { key: 'label', header: 'Segment', render: (r) => <span className="font-medium">{r.label}</span> },
    { key: 'precision', header: 'Precision', align: 'right', render: (r) => r.precision.toFixed(4) },
    { key: 'recall', header: 'Recall', align: 'right', render: (r) => r.recall.toFixed(4) },
    { key: 'f1', header: 'F1 Score', align: 'right', render: (r) => r.f1.toFixed(4) },
    { key: 'support', header: 'Support', align: 'right', render: (r) => r.support.toLocaleString() },
  ];

  const cvColumns: TableColumn<(typeof cvRowsForMetric)[number]>[] = [
    { key: 'model', header: 'Candidate Model', render: (r) => <span className="font-medium">{r.Model}</span> },
    { key: 'mean', header: 'CV Mean', align: 'right', render: (r) => r.Mean.toFixed(4) },
    { key: 'std', header: 'CV Std', align: 'right', render: (r) => r.Std.toFixed(4) },
    { key: 'folds', header: 'Folds', align: 'right', render: (r) => String(r['Valid Folds']) },
  ];

  return (
    <div className="space-y-6">
      <div className="flex flex-col md:flex-row md:items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-slate-900">
            Model Performance Analytics
          </h1>
          <p className="text-sm text-slate-600 mt-1">
            Held-out test evaluation ({finalEvaluation.metadata.n_samples.toLocaleString()} samples)
            and 5-fold stratified cross-validation candidate comparison.
          </p>
        </div>

        <div
          className="inline-flex items-center gap-1 rounded-lg bg-slate-100 p-1 border border-slate-200 self-start"
          role="group"
          aria-label="Evaluation snapshot variant"
        >
          <button
            type="button"
            onClick={() => setEvalVariant('calibrated_selected')}
            className={`px-3 py-1.5 text-xs font-medium rounded-md whitespace-nowrap cursor-pointer transition-colors ${
              evalVariant === 'calibrated_selected'
                ? 'bg-white text-slate-900 shadow-sm'
                : 'text-slate-600 hover:text-slate-900'
            }`}
          >
            Calibrated (Selected)
          </button>
          <button
            type="button"
            onClick={() => setEvalVariant('calibrated_ref')}
            className={`px-3 py-1.5 text-xs font-medium rounded-md whitespace-nowrap cursor-pointer transition-colors ${
              evalVariant === 'calibrated_ref'
                ? 'bg-white text-slate-900 shadow-sm'
                : 'text-slate-600 hover:text-slate-900'
            }`}
          >
            Calibrated (0.50 Ref)
          </button>
          <button
            type="button"
            onClick={() => setEvalVariant('uncalibrated_selected')}
            className={`px-3 py-1.5 text-xs font-medium rounded-md whitespace-nowrap cursor-pointer transition-colors ${
              evalVariant === 'uncalibrated_selected'
                ? 'bg-white text-slate-900 shadow-sm'
                : 'text-slate-600 hover:text-slate-900'
            }`}
          >
            Uncalibrated (Selected)
          </button>
        </div>
      </div>

      {/* Headline Test Metrics */}
      <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-5 gap-4">
        <MetricCard
          label="Accuracy"
          value={`${(snapshot.classification.accuracy * 100).toFixed(2)}%`}
          detail={`Balanced acc ${(snapshot.classification.balanced_accuracy * 100).toFixed(2)}%`}
        />
        <MetricCard
          label="Precision (Default)"
          value={snapshot.classification.precision.toFixed(4)}
          detail={`NPV ${snapshot.classification.negative_predictive_value.toFixed(4)}`}
        />
        <MetricCard
          label="Recall (Default)"
          value={snapshot.classification.recall.toFixed(4)}
          detail={`Specificity ${snapshot.classification.specificity.toFixed(4)}`}
        />
        <MetricCard
          label="F1 Score"
          value={snapshot.classification.f1.toFixed(4)}
          tone="low"
          detail={`Threshold ${snapshot.threshold.toFixed(2)} · F2 ${snapshot.classification.f2.toFixed(4)}`}
        />
        <MetricCard
          label="ROC-AUC"
          value={snapshot.ranking.roc_auc.toFixed(4)}
          tone="accent"
          detail={`PR-AUC ${snapshot.ranking.pr_auc.toFixed(4)} · Gini ${snapshot.ranking.gini.toFixed(4)}`}
        />
      </div>

      {/* Confusion Matrix + ROC Curve Coordinate Disclosure */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <Card className="p-4">
          <PlotlyChart
            data={confusionData.data}
            layout={confusionData.layout}
            minHeight={330}
            ariaLabel="Test split confusion matrix heatmap"
          />
        </Card>

        <Card>
          <CardHeader
            title="ROC Curve & Ranking Summary"
            subtitle="Aggregate ranking metrics reported in final_model_evaluation.json."
          />
          <div className="p-5 space-y-4">
            <div className="grid grid-cols-2 gap-4">
              <div className="rounded-lg border border-slate-200 bg-slate-50/70 p-4">
                <div className="text-xs text-slate-500">ROC-AUC (Held-Out Test)</div>
                <div className="text-2xl font-bold font-mono tabular-nums text-[#1D4ED8] mt-1">
                  {snapshot.ranking.roc_auc.toFixed(4)}
                </div>
                <div className="text-xs text-slate-500 mt-1 tabular-nums">
                  {snapshot.curves.roc.n_points.toLocaleString()} evaluated curve points
                </div>
              </div>
              <div className="rounded-lg border border-slate-200 bg-slate-50/70 p-4">
                <div className="text-xs text-slate-500">PR-AUC / Average Precision</div>
                <div className="text-2xl font-bold font-mono tabular-nums text-slate-900 mt-1">
                  {snapshot.ranking.pr_auc.toFixed(4)}
                </div>
                <div className="text-xs text-slate-500 mt-1 tabular-nums">
                  AP {snapshot.ranking.average_precision.toFixed(4)}
                </div>
              </div>
            </div>

            <div className="rounded-lg border border-slate-200 bg-slate-50 p-4 flex items-start gap-2.5 text-sm text-slate-700 leading-relaxed">
              <Info className="w-4 h-4 text-[#1D4ED8] shrink-0 mt-0.5" aria-hidden="true" />
              <div>
                <span className="font-semibold text-slate-900">
                  ROC Curve Coordinates Unavailable in Static Reports:
                </span>{' '}
                The canonical JSON artifacts record summary ranking statistics (ROC-AUC, Gini,
                PR-AUC, and point count) without exporting raw FPR/TPR coordinate arrays. Per strict
                anti-fabrication policy, no synthetic ROC curve is plotted here.
              </div>
            </div>
          </div>
        </Card>
      </div>

      {/* Cross-Validation Performance & Precision/Recall/F1 */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <Card>
          <CardHeader
            title="Cross-Validation Candidate Comparison"
            subtitle="Training-only 5-fold stratified CV across 7 candidate models."
            action={
              <label className="flex items-center gap-2 text-xs text-slate-600">
                <span>Metric:</span>
                <select
                  aria-label="Select cross-validation metric"
                  value={cvMetric}
                  onChange={(e) => setCvMetric(e.target.value)}
                  className="rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-900 focus:outline-none focus-visible:ring-2 focus-visible:ring-[#1D4ED8]"
                >
                  {CV_METRIC_OPTIONS.map((opt) => (
                    <option key={opt.key} value={opt.key}>
                      {opt.label}
                    </option>
                  ))}
                </select>
              </label>
            }
          />
          <div className="p-4">
            <PlotlyChart
              data={cvChart.data}
              layout={cvChart.layout}
              minHeight={330}
              ariaLabel="5-fold stratified cross-validation bar chart across candidate models"
            />
          </div>
        </Card>

        <Card className="p-4">
          <PlotlyChart
            data={prfComparisonChart.data}
            layout={prfComparisonChart.layout}
            minHeight={340}
            ariaLabel="Precision, recall, and F1 comparison across baseline and challenger reports"
          />
        </Card>
      </div>

      {/* Tables */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <Card>
          <CardHeader
            title="Classification Report (Test Split)"
            subtitle={`Per-class precision, recall, F1, and support at threshold ${snapshot.threshold.toFixed(2)}.`}
          />
          <DataTable
            columns={classColumns}
            rows={reportEntries}
            rowKey={(r) => r.label}
          />
        </Card>

        <Card>
          <CardHeader
            title="Cross-Validation Results Table"
            subtitle={`Mean and standard deviation across 5 folds for ${cvMetric}.`}
          />
          <DataTable
            columns={cvColumns}
            rows={cvRowsForMetric}
            rowKey={(r) => `${r.Model}-${r.Metric}`}
            highlightRow={(r) => r.Model === 'Logistic Regression'}
          />
        </Card>
      </div>
    </div>
  );
}
