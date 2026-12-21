import { useCallback, useEffect, useRef, useState } from 'react';
import type {
  AppMode,
  CustomerRiskRequest,
  DemoPredictionResponse,
  HealthResponse,
  ModelInfoResponse,
  PredictionResponse,
  SystemStatusResponse,
} from '../../shared/creditRiskSchema';
import {
  APIClientError,
  APIConnectionError,
  APIHTTPError,
  APIResponseError,
  apiClient,
} from './services/apiClient';
import {
  loadCanonicalReports,
  type CanonicalReportsBundle,
} from './services/reportsClient';
import { getStatusPollIntervalMs } from './services/config';
import { AppShell, type NavSectionId } from './components/layout/AppShell';
import { OverviewPage } from './pages/OverviewPage';
import { CreditAssessmentPage } from './pages/CreditAssessmentPage';
import { ModelPerformancePage } from './pages/ModelPerformancePage';
import { ThresholdAnalysisPage } from './pages/ThresholdAnalysisPage';
import { CalibrationPage } from './pages/CalibrationPage';
import {
  PredictionHistoryPage,
  type SessionPredictionRecord,
} from './pages/PredictionHistoryPage';
import { SystemStatusPage } from './pages/SystemStatusPage';
import { AboutProjectPage } from './pages/AboutProjectPage';

function friendlyPredictionError(err: unknown): string {
  if (err instanceof APIConnectionError) {
    return `Backend unavailable. Verify BFF and FastAPI connectivity and try again. Details: ${err.message}`;
  }
  if (err instanceof APIHTTPError) {
    return `The Credit Risk API rejected the request or could not complete prediction. ${err.message}`;
  }
  if (err instanceof APIResponseError) {
    return `The API returned an invalid response. ${err.message}`;
  }
  if (err instanceof APIClientError) {
    return `Prediction failed. ${err.message}`;
  }
  return 'Prediction failed due to an unexpected error.';
}

export function App() {
  const [activeSection, setActiveSection] = useState<NavSectionId>('overview');

  const [systemStatus, setSystemStatus] = useState<SystemStatusResponse | null>(null);
  const [healthResponse, setHealthResponse] = useState<HealthResponse | null>(null);
  const [modelInfo, setModelInfo] = useState<ModelInfoResponse | null>(null);
  const [checkingHealth, setCheckingHealth] = useState<boolean>(true);
  const [statusError, setStatusError] = useState<string>('');
  const [lastCheckedAt, setLastCheckedAt] = useState<string | null>(null);

  const [demoEnabled, setDemoEnabled] = useState<boolean>(false);

  const [reports, setReports] = useState<CanonicalReportsBundle | null>(null);
  const [reportsLoading, setReportsLoading] = useState<boolean>(true);
  const [reportsError, setReportsError] = useState<string | null>(null);

  const [lastPrediction, setLastPrediction] = useState<
    PredictionResponse | DemoPredictionResponse | null
  >(null);
  const [lastSubmittedInput, setLastSubmittedInput] = useState<CustomerRiskRequest | null>(null);
  const [predictionError, setPredictionError] = useState<string | null>(null);
  const [isSubmitting, setIsSubmitting] = useState<boolean>(false);

  const [history, setHistory] = useState<SessionPredictionRecord[]>([]);

  const mountedRef = useRef(true);
  const requestSequenceRef = useRef(0);
  const submittingRef = useRef(false);

  const checkBackend = useCallback(async () => {
    setCheckingHealth(true);
    setStatusError('');
    try {
      const [status, health] = await Promise.all([
        apiClient.getStatus(),
        apiClient.checkHealth().catch(() => null),
      ]);
      if (!mountedRef.current) return;

      setSystemStatus(status);
      setHealthResponse(health);
      setLastCheckedAt(new Date().toISOString());

      if (status.mode === 'LIVE') {
        try {
          const info = await apiClient.getModelInfo();
          if (mountedRef.current) setModelInfo(info);
        } catch {
          if (mountedRef.current) setModelInfo(null);
        }
      } else if (mountedRef.current) {
        setModelInfo(null);
      }
    } catch (err) {
      if (!mountedRef.current) return;
      setSystemStatus(null);
      setHealthResponse(null);
      setModelInfo(null);
      setStatusError(err instanceof Error ? err.message : String(err));
    } finally {
      if (mountedRef.current) setCheckingHealth(false);
    }
  }, []);

  const fetchReports = useCallback(async () => {
    setReportsLoading(true);
    setReportsError(null);
    try {
      const loaded = await loadCanonicalReports();
      if (mountedRef.current) setReports(loaded);
    } catch (err) {
      if (mountedRef.current) {
        setReportsError(err instanceof Error ? err.message : String(err));
      }
    } finally {
      if (mountedRef.current) setReportsLoading(false);
    }
  }, []);

  useEffect(() => {
    mountedRef.current = true;
    void checkBackend();
    void fetchReports();

    const intervalId = window.setInterval(() => {
      void checkBackend();
    }, getStatusPollIntervalMs());

    return () => {
      mountedRef.current = false;
      window.clearInterval(intervalId);
    };
  }, [checkBackend, fetchReports]);

  const activeMode: AppMode = demoEnabled
    ? 'DEMO'
    : systemStatus?.mode === 'LIVE'
      ? 'LIVE'
      : 'UNAVAILABLE';

  const handleToggleDemo = (enable: boolean) => {
    requestSequenceRef.current += 1;
    setDemoEnabled(enable);
    setLastPrediction(null);
    setLastSubmittedInput(null);
    setPredictionError(null);
  };

  const handlePredict = async (customerData: CustomerRiskRequest) => {
    if (submittingRef.current) return;

    submittingRef.current = true;
    setIsSubmitting(true);
    setPredictionError(null);

    const sequence = ++requestSequenceRef.current;
    const isCurrent = () => mountedRef.current && sequence === requestSequenceRef.current;

    if (activeMode === 'UNAVAILABLE') {
      setLastPrediction(null);
      setPredictionError(
        systemStatus?.message ||
          'LIVE FastAPI backend is unavailable. Configure API_BASE_URL on the server or explicitly switch to Demo Mode.'
      );
      submittingRef.current = false;
      setIsSubmitting(false);
      return;
    }

    try {
      const result =
        activeMode === 'DEMO'
          ? await apiClient.demoPredict(customerData)
          : await apiClient.predict(customerData);

      // A newer submission supersedes this one: never let stale results win.
      if (!isCurrent()) return;

      setLastPrediction(result);
      setLastSubmittedInput(customerData);

      const newRecord: SessionPredictionRecord = {
        id:
          typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function'
            ? crypto.randomUUID()
            : `${Date.now()}-${Math.random().toString(16).slice(2)}`,
        timestamp: new Date().toISOString(),
        defaultProbability: result.default_probability,
        riskLevel: result.risk_level,
        decisionThreshold: result.decision_threshold,
        mode: activeMode === 'DEMO' ? 'DEMO' : 'LIVE',
        demoType: 'is_demo' in result ? result.demo_mode_type : undefined,
        loanGrade: customerData.loan_grade,
        loanIntent: customerData.loan_intent,
      };
      setHistory((prev) => [newRecord, ...prev]);
    } catch (err) {
      if (isCurrent()) {
        setLastPrediction(null);
        setPredictionError(friendlyPredictionError(err));
      }
    } finally {
      if (isCurrent()) {
        submittingRef.current = false;
        setIsSubmitting(false);
      }
    }
  };

  return (
    <AppShell
      activeSection={activeSection}
      onSelectSection={setActiveSection}
      activeMode={activeMode}
      systemStatus={systemStatus}
      checkingHealth={checkingHealth}
      onRefreshStatus={() => void checkBackend()}
      onToggleDemo={handleToggleDemo}
      demoEnabled={demoEnabled}
    >
      {activeSection === 'overview' && (
        <OverviewPage
          reports={reports}
          reportsLoading={reportsLoading}
          reportsError={reportsError}
          onRetryReports={() => void fetchReports()}
          activeMode={activeMode}
          systemStatus={systemStatus}
          modelInfo={modelInfo}
          onNavigate={setActiveSection}
          onEnableDemo={() => {
            handleToggleDemo(true);
            setActiveSection('assessment');
          }}
        />
      )}

      {activeSection === 'assessment' && (
        <CreditAssessmentPage
          activeMode={activeMode}
          systemStatus={systemStatus}
          modelInfo={modelInfo}
          isSubmitting={isSubmitting}
          predictionError={predictionError}
          lastPrediction={lastPrediction}
          lastSubmittedInput={lastSubmittedInput}
          onSubmit={handlePredict}
          onResetResult={() => {
            setLastPrediction(null);
            setLastSubmittedInput(null);
            setPredictionError(null);
          }}
          onToggleDemo={handleToggleDemo}
          onNavigate={setActiveSection}
        />
      )}

      {activeSection === 'performance' && (
        <ModelPerformancePage
          reports={reports}
          loading={reportsLoading}
          error={reportsError}
          onRetry={() => void fetchReports()}
        />
      )}

      {activeSection === 'thresholds' && (
        <ThresholdAnalysisPage
          reports={reports}
          loading={reportsLoading}
          error={reportsError}
          onRetry={() => void fetchReports()}
          systemStatus={systemStatus}
          modelInfo={modelInfo}
        />
      )}

      {activeSection === 'calibration' && (
        <CalibrationPage
          reports={reports}
          loading={reportsLoading}
          error={reportsError}
          onRetry={() => void fetchReports()}
        />
      )}

      {activeSection === 'history' && (
        <PredictionHistoryPage
          records={history}
          onClearHistory={() => setHistory([])}
          onNavigate={setActiveSection}
        />
      )}

      {activeSection === 'status' && (
        <SystemStatusPage
          activeMode={activeMode}
          systemStatus={systemStatus}
          healthResponse={healthResponse}
          modelInfo={modelInfo}
          checkingHealth={checkingHealth}
          statusError={statusError}
          lastCheckedAt={lastCheckedAt}
          onRefresh={() => void checkBackend()}
        />
      )}

      {activeSection === 'about' && <AboutProjectPage />}
    </AppShell>
  );
}

export default App;
