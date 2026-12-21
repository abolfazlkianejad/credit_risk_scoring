import { getReportsBasePath } from './config';

export interface CalibrationBin {
  bin: number;
  lower: number;
  upper: number;
  count: number;
  mean_predicted: number;
  fraction_positive: number;
  absolute_gap: number;
  weight: number;
}

export interface CalibrationBlock {
  ranking: {
    roc_auc: number;
    gini: number;
    average_precision: number;
    pr_auc: number;
  };
  probability: {
    log_loss: number;
    brier_score: number;
    expected_calibration_error: number;
    calibration_intercept: number;
    calibration_slope: number;
  };
  flat_metrics: Record<string, number>;
  curves: {
    roc: { roc_auc: number; gini: number; n_points: number };
    precision_recall: { average_precision: number; pr_auc: number; n_points: number };
    calibration: { ece: number; bins: CalibrationBin[] };
  };
}

export interface CalibrationTrainingReport {
  dataset: string;
  n_samples: number;
  default_rate: number;
  cross_validation: {
    strategy: string;
    n_splits: number;
    shuffle: boolean;
    random_state: number;
  };
  calibrator: {
    method: string;
    fitted: boolean;
    slope: number;
    intercept: number;
    n_fit_samples: number;
    fit_positive_rate: number;
    epsilon: number;
  };
  reference_threshold: number;
  uncalibrated: CalibrationBlock;
  calibrated: CalibrationBlock;
  notes: string[];
}

export interface FinalEvaluationSnapshot {
  threshold: number;
  ranking: {
    roc_auc: number;
    gini: number;
    average_precision: number;
    pr_auc: number;
  };
  classification: {
    threshold: number;
    accuracy: number;
    balanced_accuracy: number;
    precision: number;
    recall: number;
    sensitivity: number;
    specificity: number;
    f1: number;
    f2: number;
    negative_predictive_value: number;
    false_positive_rate: number;
    false_negative_rate: number;
    matthews_corrcoef: number;
    cohens_kappa: number;
    youdens_j: number;
    true_negative: number;
    false_positive: number;
    false_negative: number;
    true_positive: number;
    n_samples: number;
    n_positive: number;
    n_negative: number;
  };
  probability: {
    log_loss: number;
    brier_score: number;
    expected_calibration_error: number;
    calibration_intercept: number;
    calibration_slope: number;
  };
  confusion_matrix: {
    true_negative: number;
    false_positive: number;
    false_negative: number;
    true_positive: number;
  };
  curves: {
    roc: { roc_auc: number; gini: number; n_points: number };
    precision_recall: { average_precision: number; pr_auc: number; n_points: number };
    calibration: { ece: number; bins: CalibrationBin[] };
  };
}

export interface FinalModelEvaluationReport {
  metadata: {
    dataset: string;
    n_samples: number;
    n_positive: number;
    n_negative: number;
    default_rate: number;
    model_type: string;
    probability_calibrated: boolean;
    calibration: CalibrationTrainingReport['calibrator'];
    decision_threshold: number;
    threshold_source: string;
    reference_threshold: number;
    notes: string[];
  };
  decision_threshold: number;
  accuracy: number;
  precision: number;
  recall: number;
  f1: number;
  roc_auc: number;
  gini_coefficient: number;
  pr_auc: number;
  confusion_matrix: {
    true_negative: number;
    false_positive: number;
    false_negative: number;
    true_positive: number;
  };
  classification_report: Record<
    string,
    number | { precision: number; recall: number; 'f1-score': number; support: number }
  >;
  calibrated: {
    at_selected_threshold: FinalEvaluationSnapshot;
    at_reference_threshold: FinalEvaluationSnapshot;
  };
  uncalibrated: {
    at_selected_threshold: FinalEvaluationSnapshot;
    at_reference_threshold: FinalEvaluationSnapshot;
  };
}

export interface SelectedThresholdReport {
  dataset: string;
  dataset_identifier: string;
  model_identifier: string;
  positive_class: string;
  oof_strategy: string;
  oof_folds: number;
  random_state: number;
  selected_threshold: number;
  selection_metric: string;
  selection_rule: string;
  selected_metrics: Record<string, number | string>;
  calibration: CalibrationTrainingReport['calibrator'];
  thresholds_evaluated: number[];
  notes: string[];
}

export interface ThresholdComparisonRow {
  threshold: number;
  accuracy: number;
  balanced_accuracy: number;
  precision: number;
  recall: number;
  specificity: number;
  f1: number;
  f2: number;
  negative_predictive_value: number;
  false_positive_rate: number;
  false_negative_rate: number;
  matthews_corrcoef: number;
  cohens_kappa: number;
  youdens_j: number;
  true_negative: number;
  false_positive: number;
  false_negative: number;
  true_positive: number;
}

export interface CrossValidationRow {
  Model: string;
  Metric: string;
  Mean: number;
  Std: number;
  'Valid Folds': number;
}

export interface EvaluationMetricsModelEntry {
  roc_auc: number;
  gini_coefficient: number;
  pr_auc: number;
  precision_default: number;
  recall_default: number;
  f1_default: number;
  confusion_matrix: {
    true_negative: number;
    false_positive: number;
    false_negative: number;
    true_positive: number;
  };
}

export interface EvaluationMetricsReport {
  baseline_logistic_regression: EvaluationMetricsModelEntry;
  challenger_lightgbm: EvaluationMetricsModelEntry;
}

export interface CanonicalReportsBundle {
  finalEvaluation: FinalModelEvaluationReport;
  calibrationTraining: CalibrationTrainingReport;
  selectedThreshold: SelectedThresholdReport;
  thresholdComparison: ThresholdComparisonRow[];
  crossValidation: CrossValidationRow[];
  evaluationMetrics: EvaluationMetricsReport;
}

export function parseCsvRecords(csvText: string): Array<Record<string, string>> {
  const lines = csvText
    .trim()
    .split(/\r?\n/)
    .filter((line) => line.trim().length > 0);
  if (lines.length < 2) return [];
  const headers = lines[0].split(',').map((h) => h.trim());
  const rows: Array<Record<string, string>> = [];

  for (let i = 1; i < lines.length; i += 1) {
    const values = lines[i].split(',').map((v) => v.trim());
    if (values.length !== headers.length) continue;
    const row: Record<string, string> = {};
    for (let j = 0; j < headers.length; j += 1) {
      row[headers[j]] = values[j];
    }
    rows.push(row);
  }
  return rows;
}

export function parseThresholdComparisonCsv(csvText: string): ThresholdComparisonRow[] {
  return parseCsvRecords(csvText).map((r) => ({
    threshold: Number(r.threshold),
    accuracy: Number(r.accuracy),
    balanced_accuracy: Number(r.balanced_accuracy),
    precision: Number(r.precision),
    recall: Number(r.recall),
    specificity: Number(r.specificity),
    f1: Number(r.f1),
    f2: Number(r.f2),
    negative_predictive_value: Number(r.negative_predictive_value),
    false_positive_rate: Number(r.false_positive_rate),
    false_negative_rate: Number(r.false_negative_rate),
    matthews_corrcoef: Number(r.matthews_corrcoef),
    cohens_kappa: Number(r.cohens_kappa),
    youdens_j: Number(r.youdens_j),
    true_negative: Number(r.true_negative),
    false_positive: Number(r.false_positive),
    false_negative: Number(r.false_negative),
    true_positive: Number(r.true_positive),
  }));
}

export function parseCrossValidationCsv(csvText: string): CrossValidationRow[] {
  return parseCsvRecords(csvText).map((r) => ({
    Model: r.Model,
    Metric: r.Metric,
    Mean: Number(r.Mean),
    Std: Number(r.Std),
    'Valid Folds': Number(r['Valid Folds']),
  }));
}

async function fetchJsonReport<T>(url: string): Promise<T> {
  const res = await fetch(url);
  if (!res.ok) {
    throw new Error(`Failed to load report ${url} (HTTP ${res.status}).`);
  }
  return (await res.json()) as T;
}

async function fetchTextReport(url: string): Promise<string> {
  const res = await fetch(url);
  if (!res.ok) {
    throw new Error(`Failed to load report ${url} (HTTP ${res.status}).`);
  }
  return res.text();
}

export async function loadCanonicalReports(
  basePath = getReportsBasePath()
): Promise<CanonicalReportsBundle> {
  const [
    finalEvaluation,
    calibrationTraining,
    selectedThreshold,
    thresholdCsv,
    cvCsv,
    evaluationMetrics,
  ] = await Promise.all([
    fetchJsonReport<FinalModelEvaluationReport>(`${basePath}/final_model_evaluation.json`),
    fetchJsonReport<CalibrationTrainingReport>(`${basePath}/calibration_training.json`),
    fetchJsonReport<SelectedThresholdReport>(`${basePath}/selected_threshold.json`),
    fetchTextReport(`${basePath}/threshold_comparison.csv`),
    fetchTextReport(`${basePath}/cross_validation_results.csv`),
    fetchJsonReport<EvaluationMetricsReport>(`${basePath}/evaluation_metrics.json`),
  ]);

  return {
    finalEvaluation,
    calibrationTraining,
    selectedThreshold,
    thresholdComparison: parseThresholdComparisonCsv(thresholdCsv),
    crossValidation: parseCrossValidationCsv(cvCsv),
    evaluationMetrics,
  };
}
