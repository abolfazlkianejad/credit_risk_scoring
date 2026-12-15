import { RefreshCw, ShieldCheck } from 'lucide-react';
import type {
  AppMode,
  HealthResponse,
  ModelInfoResponse,
  SystemStatusResponse,
} from '../../../shared/creditRiskSchema';
import { Card, CardHeader, MetricCard } from '../components/ui/Card';
import { Button } from '../components/ui/Button';
import { ModeBadge, StatusTag } from '../components/ui/Badge';
import { ErrorState } from '../components/ui/States';

interface SystemStatusPageProps {
  activeMode: AppMode;
  systemStatus: SystemStatusResponse | null;
  healthResponse: HealthResponse | null;
  modelInfo: ModelInfoResponse | null;
  checkingHealth: boolean;
  statusError: string;
  lastCheckedAt: string | null;
  onRefresh: () => void;
}

export function SystemStatusPage({
  activeMode,
  systemStatus,
  healthResponse,
  modelInfo,
  checkingHealth,
  statusError,
  lastCheckedAt,
  onRefresh,
}: SystemStatusPageProps) {
  return (
    <div className="space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-slate-900">
            System Diagnostics &amp; Status
          </h1>
          <p className="text-sm text-slate-600 mt-1">
            Live connectivity diagnostics aggregated from Express BFF endpoints{' '}
            <code className="text-xs">/api/status</code>,{' '}
            <code className="text-xs">/api/health</code>, and{' '}
            <code className="text-xs">/api/model/info</code>.
          </p>
        </div>

        <div className="flex items-center gap-2 shrink-0">
          <ModeBadge mode={activeMode} />
          <Button variant="primary" size="sm" onClick={onRefresh} disabled={checkingHealth}>
            <RefreshCw
              className={`w-3.5 h-3.5 ${checkingHealth ? 'animate-spin' : ''}`}
              aria-hidden="true"
            />
            <span>{checkingHealth ? 'Checking...' : 'Run Check'}</span>
          </Button>
        </div>
      </div>

      {statusError && (
        <ErrorState
          title="Status Check Error"
          message={statusError}
          onRetry={onRefresh}
        />
      )}

      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <MetricCard
          label="Application Mode"
          value={activeMode}
          tone={activeMode === 'LIVE' ? 'low' : activeMode === 'DEMO' ? 'medium' : 'high'}
          detail={systemStatus?.message ?? 'Awaiting BFF status response'}
        />
        <MetricCard
          label="API_BASE_URL Configured"
          value={systemStatus?.fastapi_configured ? 'Configured' : 'Unset'}
          tone={systemStatus?.fastapi_configured ? 'low' : 'high'}
          detail="Server-side environment variable only"
        />
        <MetricCard
          label="FastAPI Reachability"
          value={systemStatus?.fastapi_reachable ? 'Reachable' : 'Unreachable'}
          tone={systemStatus?.fastapi_reachable ? 'low' : 'high'}
          detail={healthResponse ? `API status: ${healthResponse.api_status}` : 'No upstream health'}
        />
        <MetricCard
          label="Model Bundle Readiness"
          value={systemStatus?.model_loaded ? 'Loaded' : 'Not Loaded'}
          tone={systemStatus?.model_loaded ? 'low' : 'high'}
          detail={`Artifact present: ${systemStatus?.model_artifact_available ? 'Yes' : 'No'}`}
        />
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <Card>
          <CardHeader
            title="Threshold & Metadata Resolution"
            subtitle="Authoritative threshold source and model runtime schema counts."
          />
          <div className="px-5 py-4 divide-y divide-slate-100 text-sm">
            <div className="py-2.5 flex items-center justify-between">
              <span className="text-slate-600">Resolved Decision Threshold</span>
              <span className="font-mono tabular-nums font-semibold text-slate-900">
                {systemStatus?.decision_threshold !== null &&
                systemStatus?.decision_threshold !== undefined
                  ? systemStatus.decision_threshold.toFixed(2)
                  : 'Unavailable'}
              </span>
            </div>
            <div className="py-2.5 flex items-center justify-between">
              <span className="text-slate-600">Threshold Source</span>
              <StatusTag
                tone={systemStatus?.threshold_source === 'live_backend' ? 'low' : 'neutral'}
                label={systemStatus?.threshold_source ?? 'unavailable'}
              />
            </div>
            <div className="py-2.5 flex items-center justify-between">
              <span className="text-slate-600">Model Type (Live /model/info)</span>
              <span className="font-medium text-slate-900">
                {modelInfo?.model_type ?? 'Unavailable (LIVE backend offline)'}
              </span>
            </div>
            <div className="py-2.5 flex items-center justify-between">
              <span className="text-slate-600">Feature Dimensions</span>
              <span className="font-mono tabular-nums text-slate-900">
                {modelInfo
                  ? `${modelInfo.raw_feature_count} raw -> ${modelInfo.processed_feature_count} processed`
                  : '11 raw (contract)'}
              </span>
            </div>
            <div className="py-2.5 flex items-center justify-between">
              <span className="text-slate-600">Last Successful Status Check</span>
              <span className="font-mono tabular-nums text-xs text-slate-700">
                {lastCheckedAt ? new Date(lastCheckedAt).toLocaleString() : 'Not yet recorded'}
              </span>
            </div>
          </div>
        </Card>

        <Card>
          <CardHeader
            title="Boundary & Security Isolation"
            subtitle="Server-side BFF proxy architecture guarantees."
          />
          <div className="p-5 space-y-3 text-sm text-slate-700 leading-relaxed">
            <div className="flex items-start gap-2.5">
              <ShieldCheck className="w-4 h-4 text-[#15803D] shrink-0 mt-0.5" aria-hidden="true" />
              <span>
                <strong>No Exposed Upstream URLs:</strong> The browser communicates exclusively with
                same-origin Express endpoints under <code className="text-xs">/api/*</code>.{' '}
                <code className="text-xs">API_BASE_URL</code> and server secrets are never serialized
                into browser payloads or client bundles.
              </span>
            </div>
            <div className="flex items-start gap-2.5">
              <ShieldCheck className="w-4 h-4 text-[#15803D] shrink-0 mt-0.5" aria-hidden="true" />
              <span>
                <strong>No Silent Fallback:</strong> When FastAPI is unconfigured or degraded,{' '}
                <code className="text-xs">POST /api/predict</code> returns HTTP{' '}
                <code className="text-xs">503</code> rather than substituting demo output.
              </span>
            </div>
            <div className="flex items-start gap-2.5">
              <ShieldCheck className="w-4 h-4 text-[#15803D] shrink-0 mt-0.5" aria-hidden="true" />
              <span>
                <strong>Deployment Dependency:</strong> Real LIVE ML inference requires deploying the
                canonical Python FastAPI service with packaged joblib artifacts and configuring
                server-side <code className="text-xs">API_BASE_URL</code>.
              </span>
            </div>
          </div>
        </Card>
      </div>
    </div>
  );
}
