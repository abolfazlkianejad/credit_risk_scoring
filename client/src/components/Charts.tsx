import { useMemo } from 'react';
import type * as PlotlyTypes from 'plotly.js';
import { PlotlyChart } from './PlotlyChart';

const BRAND_BLUE = '#1D4ED8';
const BRAND_NAVY = '#0F172A';
const RISK_LOW = '#15803D';
const RISK_HIGH = '#B91C1C';
const SOFT_LOW = '#DCFCE7';
const SOFT_HIGH = '#FEE2E2';

function validateProbability(value: number, name: string): number {
  if (!Number.isFinite(value) || value < 0 || value > 1) {
    throw new Error(`${name} must be in the range [0, 1].`);
  }
  return value;
}

export function formatPercentageComparison(
  probability: number,
  threshold: number
): [string, string] {
  const probabilityValue = validateProbability(probability, 'default_probability');
  const thresholdValue = validateProbability(threshold, 'decision_threshold');
  const probabilityPct = probabilityValue * 100;
  const thresholdPct = thresholdValue * 100;
  const highRisk = probabilityValue >= thresholdValue;

  for (const precision of [2, 4, 6, 12]) {
    const probabilityText = probabilityPct.toFixed(precision);
    const thresholdText = thresholdPct.toFixed(precision);
    const renderedProbability = Number.parseFloat(probabilityText);
    const renderedThreshold = Number.parseFloat(thresholdText);

    if ((renderedProbability >= renderedThreshold) === highRisk) {
      return [`${probabilityText}%`, `${thresholdText}%`];
    }
  }

  return [`${probabilityPct}%`, `${thresholdPct}%`];
}

interface ChartProps {
  defaultProbability: number;
  decisionThreshold: number;
}

export function ProbabilityGauge({ defaultProbability, decisionThreshold }: ChartProps) {
  const { data, layout } = useMemo(() => {
    const probability = validateProbability(defaultProbability, 'default_probability');
    const threshold = validateProbability(decisionThreshold, 'decision_threshold');
    const probabilityPct = probability * 100;
    const thresholdPct = threshold * 100;
    const barColor = probability >= threshold ? RISK_HIGH : RISK_LOW;

    const chartData: PlotlyTypes.Data[] = [
      {
        type: 'indicator',
        mode: 'gauge+number',
        value: probabilityPct,
        number: { suffix: '%', valueformat: '.4f', font: { size: 32, color: BRAND_NAVY } },
        title: { text: 'Calibrated Default Probability (%)', font: { size: 14, color: BRAND_NAVY } },
        gauge: {
          axis: { range: [0, 100], ticksuffix: '%' },
          bar: { color: barColor, thickness: 0.28 },
          bgcolor: '#FFFFFF',
          borderwidth: 1,
          bordercolor: '#E2E8F0',
          steps: [
            { range: [0, thresholdPct], color: SOFT_LOW },
            { range: [thresholdPct, 100], color: SOFT_HIGH },
          ],
          threshold: {
            line: { color: BRAND_NAVY, width: 3 },
            thickness: 0.85,
            value: thresholdPct,
          },
        },
      } as unknown as PlotlyTypes.Data,
    ];

    const chartLayout: Partial<PlotlyTypes.Layout> = {
      height: 310,
      margin: { l: 28, r: 28, t: 54, b: 20 },
    };

    return { data: chartData, layout: chartLayout };
  }, [defaultProbability, decisionThreshold]);

  return (
    <PlotlyChart
      data={data}
      layout={layout}
      minHeight={310}
      ariaLabel="Default probability gauge relative to decision threshold"
    />
  );
}

export function ProbabilityVsThresholdChart({
  defaultProbability,
  decisionThreshold,
}: ChartProps) {
  const { data, layout } = useMemo(() => {
    const probability = validateProbability(defaultProbability, 'default_probability');
    const threshold = validateProbability(decisionThreshold, 'decision_threshold');
    const probabilityPct = probability * 100;
    const thresholdPct = threshold * 100;
    const highRisk = probability >= threshold;
    const probabilityColor = highRisk ? RISK_HIGH : RISK_LOW;
    const [probabilityText, thresholdText] = formatPercentageComparison(probability, threshold);
    const upper = Math.max(probabilityPct, thresholdPct, 1.0);

    const chartData: PlotlyTypes.Data[] = [
      {
        type: 'bar',
        name: 'Probability Comparison',
        x: ['Calibrated Probability', 'Decision Threshold'],
        y: [probabilityPct, thresholdPct],
        marker: { color: [probabilityColor, BRAND_BLUE] },
        text: [probabilityText, thresholdText],
        textposition: 'outside',
        hovertemplate: '%{x}: %{y:.4f}%<extra></extra>',
      },
    ];

    const chartLayout: Partial<PlotlyTypes.Layout> = {
      title: { text: 'Calibrated Probability vs. Decision Cutoff', font: { size: 14 } },
      height: 310,
      margin: { l: 52, r: 24, t: 54, b: 44 },
      yaxis: {
        title: { text: 'Probability (%)' },
        range: [0, Math.min(105, upper * 1.24)],
        gridcolor: '#E2E8F0',
      },
      xaxis: { title: { text: 'Metric' } },
      showlegend: false,
    };

    return { data: chartData, layout: chartLayout };
  }, [defaultProbability, decisionThreshold]);

  return (
    <PlotlyChart
      data={data}
      layout={layout}
      minHeight={310}
      ariaLabel="Bar chart comparing calibrated probability against decision threshold"
    />
  );
}
