import fs from 'node:fs';
import path from 'node:path';
import { describe, expect, it, vi } from 'vitest';
import {
  loadCanonicalReports,
  parseCrossValidationCsv,
  parseThresholdComparisonCsv,
} from '../../client/src/services/reportsClient';

const REPORTS_DIR = path.resolve(process.cwd(), 'client/public/data/model-reports');

describe('Canonical Reports Loader & Analytics Integrity', () => {
  it('parses all 17 rows of threshold_comparison.csv and 7 models in cross_validation_results.csv', () => {
    const thresholdCsv = fs.readFileSync(
      path.join(REPORTS_DIR, 'threshold_comparison.csv'),
      'utf-8'
    );
    const cvCsv = fs.readFileSync(
      path.join(REPORTS_DIR, 'cross_validation_results.csv'),
      'utf-8'
    );

    const thresholds = parseThresholdComparisonCsv(thresholdCsv);
    expect(thresholds).toHaveLength(17);
    expect(thresholds[0].threshold).toBeCloseTo(0.1, 6);
    expect(thresholds[16].threshold).toBeCloseTo(0.9, 6);

    const row03 = thresholds.find((r) => Math.abs(r.threshold - 0.3) < 1e-6);
    expect(row03).toBeDefined();
    expect(row03?.f1).toBeCloseTo(0.6370018975, 6);
    expect(row03?.precision).toBeCloseTo(0.5531389026, 6);
    expect(row03?.recall).toBeCloseTo(0.7508387385, 6);
    expect(row03?.true_negative).toBe(4817);
    expect(row03?.false_positive).toBe(2712);
    expect(row03?.false_negative).toBe(1114);
    expect(row03?.true_positive).toBe(3357);

    const cvRows = parseCrossValidationCsv(cvCsv);
    expect(cvRows).toHaveLength(126);
    const models = new Set(cvRows.map((r) => r.Model));
    expect(models.size).toBe(7);
    expect(models.has('Logistic Regression')).toBe(true);
    expect(models.has('Optimized LightGBM')).toBe(true);

    const lrAuc = cvRows.find((r) => r.Model === 'Logistic Regression' && r.Metric === 'roc_auc');
    expect(lrAuc?.Mean).toBeCloseTo(0.777281, 5);
    expect(lrAuc?.['Valid Folds']).toBe(5);
  });

  it('loads all 6 canonical report artifacts and verifies confusion matrix, calibration bins, and threshold consistency', async () => {
    const fetchSpy = vi.spyOn(globalThis, 'fetch').mockImplementation(async (input) => {
      const urlStr = String(input);
      const fileName = urlStr.split('/').pop() || '';
      const content = fs.readFileSync(path.join(REPORTS_DIR, fileName), 'utf-8');
      return new Response(content, { status: 200 });
    });

    const bundle = await loadCanonicalReports();
    expect(bundle.selectedThreshold.selected_threshold).toBe(0.3);
    expect(bundle.finalEvaluation.decision_threshold).toBe(0.3);
    expect(bundle.finalEvaluation.roc_auc).toBeCloseTo(0.7882676, 5);
    expect(bundle.finalEvaluation.f1).toBeCloseTo(0.649643, 5);
    expect(bundle.finalEvaluation.metadata.n_samples).toBe(3000);

    const cm = bundle.finalEvaluation.confusion_matrix;
    expect(cm.true_negative + cm.false_positive + cm.false_negative + cm.true_positive).toBe(3000);
    expect(cm).toEqual({
      true_negative: 1202,
      false_positive: 680,
      false_negative: 253,
      true_positive: 865,
    });

    // Calibration integrity (OOF 12,000 + Test 3,000 bins sum to sample counts)
    expect(bundle.calibrationTraining.calibrator.method).toBe('platt_scaling');
    expect(bundle.calibrationTraining.uncalibrated.probability.expected_calibration_error).toBeCloseTo(
      0.096536,
      5
    );
    expect(bundle.calibrationTraining.calibrated.probability.expected_calibration_error).toBeCloseTo(
      0.010646,
      5
    );
    const trainCalBins = bundle.calibrationTraining.calibrated.curves.calibration.bins;
    expect(trainCalBins).toHaveLength(10);
    expect(trainCalBins.reduce((acc, b) => acc + b.count, 0)).toBe(12000);

    const testCalBins =
      bundle.finalEvaluation.calibrated.at_selected_threshold.curves.calibration.bins;
    expect(testCalBins).toHaveLength(10);
    expect(testCalBins.reduce((acc, b) => acc + b.count, 0)).toBe(3000);

    expect(bundle.evaluationMetrics.baseline_logistic_regression.roc_auc).toBeCloseTo(0.7883, 4);
    expect(bundle.evaluationMetrics.challenger_lightgbm.roc_auc).toBeCloseTo(0.7773, 4);

    fetchSpy.mockRestore();
  });

  it('throws descriptive error when a report endpoint returns non-OK HTTP status', async () => {
    const fetchSpy = vi
      .spyOn(globalThis, 'fetch')
      .mockResolvedValue(new Response('Not Found', { status: 404 }));

    await expect(loadCanonicalReports()).rejects.toThrow('Failed to load report');
    fetchSpy.mockRestore();
  });
});
