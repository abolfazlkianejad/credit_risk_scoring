import { AlertTriangle, CloudOff } from 'lucide-react';
import type {
  AppMode,
  CustomerRiskRequest,
  DemoPredictionResponse,
  ModelInfoResponse,
  PredictionResponse,
  SystemStatusResponse,
} from '../../../shared/creditRiskSchema';
import { InputForm } from '../components/InputForm';
import { PredictionResult } from '../components/PredictionResult';
import { Button } from '../components/ui/Button';
import { ErrorState } from '../components/ui/States';
import { ModeBadge } from '../components/ui/Badge';
import type { NavSectionId } from '../components/layout/AppShell';

interface CreditAssessmentPageProps {
  activeMode: AppMode;
  systemStatus: SystemStatusResponse | null;
  modelInfo: ModelInfoResponse | null;
  isSubmitting: boolean;
  predictionError: string | null;
  lastPrediction: PredictionResponse | DemoPredictionResponse | null;
  lastSubmittedInput: CustomerRiskRequest | null;
  onSubmit: (customer: CustomerRiskRequest) => Promise<void>;
  onResetResult: () => void;
  onToggleDemo: (enabled: boolean) => void;
  onNavigate: (section: NavSectionId) => void;
}

export function CreditAssessmentPage({
  activeMode,
  systemStatus,
  modelInfo,
  isSubmitting,
  predictionError,
  lastPrediction,
  lastSubmittedInput,
  onSubmit,
  onResetResult,
  onToggleDemo,
  onNavigate,
}: CreditAssessmentPageProps) {
  return (
    <div className="space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-slate-900">Credit Assessment</h1>
          <p className="text-sm text-slate-600 mt-1">
            Validate and score an applicant profile across the 11-feature credit risk contract.
          </p>
        </div>
        <ModeBadge mode={activeMode} />
      </div>

      {activeMode === 'UNAVAILABLE' && (
        <div className="rounded-xl border border-[#FECACA] bg-[#FEF2F2] px-5 py-4 flex flex-col sm:flex-row sm:items-center justify-between gap-4">
          <div className="flex items-start gap-3">
            <CloudOff className="w-5 h-5 text-[#B91C1C] shrink-0 mt-0.5" aria-hidden="true" />
            <div>
              <h2 className="text-sm font-semibold text-[#991B1B]">
                LIVE Prediction Submission Blocked
              </h2>
              <p className="text-sm text-[#7F1D1D] mt-0.5 leading-relaxed">
                {systemStatus?.message ||
                  'FastAPI backend is unreachable or model artifacts are not loaded.'}{' '}
                Live predictions cannot be executed until the Python FastAPI service is connected.
              </p>
            </div>
          </div>
          <div className="flex items-center gap-2 shrink-0">
            <Button variant="secondary" size="sm" onClick={() => onNavigate('status')}>
              System Status
            </Button>
            <Button variant="primary" size="sm" onClick={() => onToggleDemo(true)}>
              Use Demo Mode
            </Button>
          </div>
        </div>
      )}

      {activeMode === 'DEMO' && (
        <div className="rounded-xl border border-[#FDE68A] bg-[#FFFBEB] px-5 py-4 flex flex-col sm:flex-row sm:items-center justify-between gap-4">
          <div className="flex items-start gap-3">
            <AlertTriangle className="w-5 h-5 text-[#B45309] shrink-0 mt-0.5" aria-hidden="true" />
            <div className="text-sm text-[#78350F] leading-relaxed">
              <span className="font-semibold text-[#92400E]">
                DEMO MODE — NOT A LIVE ML PREDICTION:
              </span>{' '}
              Submitting the default canonical sample displays the documented calibrated README
              output (<code className="text-xs">0.1634 / LOW_RISK</code>). Custom applicant inputs
              return a non-predictive schema preview only.
            </div>
          </div>
          <Button variant="secondary" size="sm" onClick={() => onToggleDemo(false)}>
            Exit Demo Mode
          </Button>
        </div>
      )}

      <InputForm
        onSubmit={onSubmit}
        isSubmitting={isSubmitting}
        activeMode={activeMode}
        onResetResult={onResetResult}
      />

      {predictionError && (
        <ErrorState title="Prediction Request Failed" message={predictionError} />
      )}

      {lastPrediction && (
        <PredictionResult
          prediction={lastPrediction}
          submittedInput={lastSubmittedInput}
          modelInfo={modelInfo}
        />
      )}
    </div>
  );
}
