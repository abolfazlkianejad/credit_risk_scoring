import { ExternalLink, GitCommit, Layers, ShieldAlert } from 'lucide-react';
import { Card, CardHeader } from '../components/ui/Card';

export function AboutProjectPage() {
  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold tracking-tight text-slate-900">About Project</h1>
        <p className="text-sm text-slate-600 mt-1 max-w-3xl leading-relaxed">
          Architecture, canonical repository synchronization, ML pipeline design, and governance
          boundaries for the Credit Risk Scoring System.
        </p>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <Card>
          <CardHeader
            title="Split Production Architecture"
            subtitle="Isolated React + Express BFF frontend paired with external Python FastAPI ML service."
          />
          <div className="p-5 space-y-3 text-sm text-slate-700 leading-relaxed">
            <pre className="rounded-lg border border-slate-200 bg-slate-50 p-4 text-xs font-mono text-slate-800 overflow-x-auto">
{`React Browser (Vite SPA)
    |  (same-origin HTTP /api/*)
    v
Express BFF (Node.js 22)
    |  (server-side API_BASE_URL)
    v
External Python FastAPI (src.api.main:app)
    |  (scikit-learn + Platt calibrator + threshold bundle)
    v
Calibrated ML Prediction`}
            </pre>
            <p className="text-xs text-slate-600 leading-relaxed">
              Preprocessing, domain feature engineering (11 raw fields expanding to 28 processed
              features), Platt probability calibration, and threshold classification remain strictly
              in the Python ML service and are never recreated in TypeScript.
            </p>
          </div>
        </Card>

        <Card>
          <CardHeader
            title="Canonical Repository Provenance"
            subtitle="Reports and schemas synchronized with the verified Python ML codebase."
          />
          <div className="p-5 space-y-3 text-sm text-slate-700">
            <div className="flex items-start gap-2.5">
              <ExternalLink className="w-4 h-4 text-[#1D4ED8] shrink-0 mt-0.5" aria-hidden="true" />
              <div>
                <div className="text-xs font-medium text-slate-500">GitHub Repository</div>
                <a
                  href="https://github.com/abolfazlkianejad/credit_risk_scoring"
                  target="_blank"
                  rel="noopener noreferrer"
                  className="text-sm font-medium text-[#1D4ED8] hover:underline break-all"
                >
                  https://github.com/abolfazlkianejad/credit_risk_scoring
                </a>
              </div>
            </div>

            <div className="flex items-start gap-2.5">
              <GitCommit className="w-4 h-4 text-[#1D4ED8] shrink-0 mt-0.5" aria-hidden="true" />
              <div>
                <div className="text-xs font-medium text-slate-500">Verified Canonical Commit</div>
                <code className="text-xs font-mono text-slate-900 break-all">
                  b9ca8c7a51de598d4a969f740acd30008c13ee1f
                </code>
              </div>
            </div>

            <div className="flex items-start gap-2.5">
              <Layers className="w-4 h-4 text-[#1D4ED8] shrink-0 mt-0.5" aria-hidden="true" />
              <div>
                <div className="text-xs font-medium text-slate-500">Imported Canonical Reports</div>
                <p className="text-xs text-slate-600 mt-0.5">
                  <code className="font-mono">final_model_evaluation.json</code>,{' '}
                  <code className="font-mono">calibration_training.json</code>,{' '}
                  <code className="font-mono">selected_threshold.json</code>,{' '}
                  <code className="font-mono">threshold_comparison.csv</code>,{' '}
                  <code className="font-mono">cross_validation_results.csv</code>, and{' '}
                  <code className="font-mono">evaluation_metrics.json</code>.
                </p>
              </div>
            </div>
          </div>
        </Card>
      </div>

      <Card>
        <CardHeader
          title="Experimental Scope & Limitations"
          subtitle="Mandatory governance disclaimers for portfolio review."
        />
        <div className="p-5 space-y-2.5 text-sm text-slate-700 leading-relaxed">
          <div className="flex items-start gap-2.5">
            <ShieldAlert className="w-4 h-4 text-[#B45309] shrink-0 mt-0.5" aria-hidden="true" />
            <span>
              <strong>Synthetic Training Data:</strong> All model evaluations, calibration curves,
              and thresholds were derived from a synthetic 15,000-record dataset. Results do not
              establish generalization, calibration, or fairness on real consumer lending populations.
            </span>
          </div>
          <div className="flex items-start gap-2.5">
            <ShieldAlert className="w-4 h-4 text-[#B45309] shrink-0 mt-0.5" aria-hidden="true" />
            <span>
              <strong>Not Certified for Lending Decisions:</strong> This application is an
              experimental decision-support demonstration and is not compliant with ECOA, FCRA,
              GDPR, or institutional model-risk governance without independent validation and policy
              calibration.
            </span>
          </div>
        </div>
      </Card>
    </div>
  );
}
