import { AlertTriangle, CheckCircle2, Info } from 'lucide-react';
import {
  FIELD_LABELS,
  RAW_FEATURES,
  type CustomerRiskRequest,
  type DemoPredictionResponse,
  type ModelInfoResponse,
  type PredictionResponse,
} from '../../../shared/creditRiskSchema';
import {
  formatPercentageComparison,
  ProbabilityGauge,
  ProbabilityVsThresholdChart,
} from './Charts';
import { Card, CardHeader, MetricCard } from './ui/Card';
import { RiskBadge, StatusTag } from './ui/Badge';

interface PredictionResultProps {
  prediction: PredictionResponse | DemoPredictionResponse;
  submittedInput?: CustomerRiskRequest | null;
  modelInfo?: ModelInfoResponse | null;
}

export function PredictionResult({
  prediction,
  submittedInput,
  modelInfo,
}: PredictionResultProps) {
  const isDemo = 'is_demo' in prediction && prediction.is_demo;
  const isNonPredictiveDemo =
    isDemo && prediction.demo_mode_type === 'non_predictive_preview';

  const thresholdFormatted = `${(prediction.decision_threshold * 100).toFixed(2)}%`;

  if (isNonPredictiveDemo) {
    return (
      <section aria-labelledby="prediction-results-heading" className="space-y-5">
        <div className="rounded-xl border border-[#FDE68A] bg-[#FFFBEB] px-5 py-4 flex items-start gap-3">
          <AlertTriangle className="w-5 h-5 text-[#B45309] shrink-0 mt-0.5" aria-hidden="true" />
          <div>
            <h2 id="prediction-results-heading" className="text-sm font-semibold text-[#92400E]">
              DEMO MODE — NOT A LIVE ML PREDICTION
            </h2>
            <p className="text-sm text-[#78350F] mt-1 leading-relaxed">
              {prediction.demo_notice}
            </p>
          </div>
        </div>

        <Card>
          <CardHeader
            title="Schema-Validated Non-Predictive Preview"
            subtitle="Custom applicant profiles are validated against the 11-feature API contract without fabricating a probability or risk classification."
            action={<StatusTag tone="medium" label="No Model Score Generated" />}
          />
          <div className="p-5 grid grid-cols-1 sm:grid-cols-3 gap-4">
            <MetricCard label="Default Probability" value="Requires LIVE API" tone="neutral" />
            <MetricCard label="Risk Classification" value="Not Scored" tone="neutral" />
            <MetricCard
              label="Canonical Decision Threshold"
              value={thresholdFormatted}
              detail="Loaded dynamically from selected_threshold.json"
            />
          </div>
        </Card>

        {submittedInput && <SubmittedInputSummary input={submittedInput} />}
      </section>
    );
  }

  const { default_probability, risk_level, decision_threshold } = prediction;
  if (default_probability === null || risk_level === null) {
    return null;
  }

  const isHighRisk = risk_level === 'HIGH_RISK';
  const [formattedProbability, formattedThreshold] = formatPercentageComparison(
    default_probability,
    decision_threshold
  );

  const relation = isHighRisk
    ? `Calibrated default probability (${formattedProbability}) is at or above the active decision threshold (${formattedThreshold}), so the backend returned HIGH_RISK.`
    : `Calibrated default probability (${formattedProbability}) is below the active decision threshold (${formattedThreshold}), so the backend returned LOW_RISK.`;

  return (
    <section aria-labelledby="prediction-results-heading" className="space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-3">
          <h2 id="prediction-results-heading" className="text-xl font-bold text-slate-900">
            {isDemo ? 'Demo Sample Preview Results' : 'Prediction Results'}
          </h2>
          {isDemo ? (
            <StatusTag tone="medium" label="DEMO MODE — NOT A LIVE ML PREDICTION" />
          ) : (
            <StatusTag tone="low" label="LIVE FastAPI Response" />
          )}
        </div>
        <RiskBadge riskLevel={risk_level} />
      </div>

      {isDemo && (
        <div className="rounded-xl border border-[#FDE68A] bg-[#FFFBEB] px-5 py-4 flex items-start gap-3">
          <AlertTriangle className="w-5 h-5 text-[#B45309] shrink-0 mt-0.5" aria-hidden="true" />
          <div className="text-sm text-[#78350F] leading-relaxed">
            <span className="font-semibold text-[#92400E]">DEMO MODE — NOT A LIVE ML PREDICTION:</span>{' '}
            {prediction.demo_notice}
          </div>
        </div>
      )}

      <div className="crs-result-note" role="note">
        Classification is determined by comparing predicted probability with the configured
        decision threshold. A lower score does not mean <strong>zero risk</strong>.
      </div>

      {/* KPI Metrics */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <MetricCard
          label="Calibrated Default Probability"
          value={formattedProbability}
          tone={isHighRisk ? 'high' : 'low'}
          detail="Platt-calibrated default probability returned by endpoint"
        />
        <MetricCard
          label="Risk Classification"
          value={risk_level}
          tone={isHighRisk ? 'high' : 'low'}
          detail="Authoritative classification from API response"
        />
        <MetricCard
          label="Decision Threshold"
          value={formattedThreshold}
          tone="accent"
          detail={isDemo ? 'Canonical report cutoff' : 'Loaded from active model bundle'}
        />
        <MetricCard
          label="Prediction Status"
          value={isDemo ? 'Canonical Demo' : 'LIVE Verified'}
          tone={isDemo ? 'medium' : 'low'}
          detail={
            modelInfo
              ? `${modelInfo.model_type} · v${modelInfo.project_version}`
              : 'LogisticRegression · v0.1.0'
          }
        />
      </div>

      {/* Probability vs Threshold Visualizations */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <Card className="p-4">
          <ProbabilityGauge
            defaultProbability={default_probability}
            decisionThreshold={decision_threshold}
          />
        </Card>
        <Card className="p-4">
          <ProbabilityVsThresholdChart
            defaultProbability={default_probability}
            decisionThreshold={decision_threshold}
          />
        </Card>
      </div>

      {/* Probability & Decision Rule Distinction */}
      <Card>
        <CardHeader
          title="Decision Rule & Probability Distinction"
          subtitle="Interpretation strictly grounded in the API response without fabricated SHAP or feature attributions."
        />
        <div className="p-5 space-y-3 text-sm text-slate-700 leading-relaxed">
          <div className="grid grid-cols-1 md:grid-cols-3 gap-4 pb-3 border-b border-slate-100">
            <div>
              <div className="text-xs font-medium text-slate-500">Raw Probability (Uncalibrated)</div>
              <div className="font-medium text-slate-900 mt-1">Not exposed per prediction</div>
              <p className="text-xs text-slate-500 mt-0.5">
                FastAPI <code className="text-xs">/predict</code> returns only the final calibrated
                probability. Aggregate raw vs. calibrated metrics are in Calibration Analytics.
              </p>
            </div>
            <div>
              <div className="text-xs font-medium text-slate-500">Calibrated Probability</div>
              <div className="font-mono tabular-nums font-semibold text-slate-900 mt-1">
                {default_probability.toFixed(6)} ({formattedProbability})
              </div>
              <p className="text-xs text-slate-500 mt-0.5">
                Output of the model pipeline with Platt scaling applied server-side.
              </p>
            </div>
            <div>
              <div className="text-xs font-medium text-slate-500">Decision Threshold</div>
              <div className="font-mono tabular-nums font-semibold text-slate-900 mt-1">
                {decision_threshold.toFixed(2)} ({formattedThreshold})
              </div>
              <p className="text-xs text-slate-500 mt-0.5">
                Scores at or above cutoff map to <code>HIGH_RISK</code>; below map to{' '}
                <code>LOW_RISK</code>.
              </p>
            </div>
          </div>

          <div className="flex items-start gap-2.5 text-sm text-slate-700">
            <CheckCircle2 className="w-4 h-4 text-[#1D4ED8] shrink-0 mt-0.5" aria-hidden="true" />
            <span>{relation}</span>
          </div>

          <div className="flex items-start gap-2.5 text-xs text-slate-500 pt-1">
            <Info className="w-4 h-4 text-slate-400 shrink-0 mt-0.5" aria-hidden="true" />
            <span>
              Feature-level attributions (such as SHAP) are not returned by the FastAPI prediction
              endpoint for the packaged Logistic Regression bundle and are intentionally omitted.
            </span>
          </div>
        </div>
      </Card>

      {submittedInput && <SubmittedInputSummary input={submittedInput} />}

      {/* Required Experimental Disclaimer */}
      <div className="rounded-xl border border-slate-200 bg-slate-50 px-5 py-3.5 text-xs text-slate-600 leading-relaxed">
        This assessment is an experimental ML output based on a synthetic dataset. It is not a
        validated banking decision system and does not provide legal, financial, or lending approval
        advice. `LOW_RISK` does not mean zero risk. The explanation above describes the threshold
        rule, not a causal explanation.
      </div>
    </section>
  );
}

function SubmittedInputSummary({ input }: { input: CustomerRiskRequest }) {
  return (
    <Card>
      <CardHeader
        title="Submitted Applicant Input Summary"
        subtitle="Exact 11 raw feature values evaluated for this request."
      />
      <div className="p-5 grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-4 gap-3">
        {RAW_FEATURES.map((key) => (
          <div key={key} className="rounded-lg border border-slate-100 bg-slate-50/70 px-3 py-2">
            <div className="text-xs text-slate-500 truncate">{FIELD_LABELS[key] ?? key}</div>
            <div className="text-sm font-medium text-slate-900 font-mono tabular-nums mt-0.5 truncate">
              {String(input[key])}
            </div>
          </div>
        ))}
      </div>
    </Card>
  );
}
