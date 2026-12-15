import { useMemo, useState } from 'react';
import { ArrowUpDown, Trash2 } from 'lucide-react';
import type { RiskLevel } from '../../../shared/creditRiskSchema';
import { Card, CardHeader } from '../components/ui/Card';
import { Button } from '../components/ui/Button';
import { RiskBadge, StatusTag } from '../components/ui/Badge';
import { DataTable, type TableColumn } from '../components/ui/DataTable';
import { EmptyState } from '../components/ui/States';
import { Modal } from '../components/ui/Modal';
import type { NavSectionId } from '../components/layout/AppShell';

export interface SessionPredictionRecord {
  id: string;
  timestamp: string;
  defaultProbability: number | null;
  riskLevel: RiskLevel | null;
  decisionThreshold: number;
  mode: 'LIVE' | 'DEMO';
  demoType?: 'canonical_sample' | 'non_predictive_preview';
  loanGrade: string;
  loanIntent: string;
}

interface PredictionHistoryPageProps {
  records: SessionPredictionRecord[];
  onClearHistory: () => void;
  onNavigate: (section: NavSectionId) => void;
}

type ModeFilter = 'ALL' | 'LIVE' | 'DEMO';
type RiskFilter = 'ALL' | 'LOW_RISK' | 'HIGH_RISK';
type SortField = 'timestamp' | 'probability';
type SortDir = 'desc' | 'asc';

export function PredictionHistoryPage({
  records,
  onClearHistory,
  onNavigate,
}: PredictionHistoryPageProps) {
  const [modeFilter, setModeFilter] = useState<ModeFilter>('ALL');
  const [riskFilter, setRiskFilter] = useState<RiskFilter>('ALL');
  const [sortField, setSortField] = useState<SortField>('timestamp');
  const [sortDir, setSortDir] = useState<SortDir>('desc');
  const [confirmClearOpen, setConfirmClearOpen] = useState(false);

  const filteredAndSorted = useMemo(() => {
    const filtered = records.filter((rec) => {
      if (modeFilter !== 'ALL' && rec.mode !== modeFilter) return false;
      if (riskFilter !== 'ALL' && rec.riskLevel !== riskFilter) return false;
      return true;
    });

    return [...filtered].sort((a, b) => {
      if (sortField === 'probability') {
        const pa = a.defaultProbability ?? -1;
        const pb = b.defaultProbability ?? -1;
        return sortDir === 'asc' ? pa - pb : pb - pa;
      }
      const ta = new Date(a.timestamp).getTime();
      const tb = new Date(b.timestamp).getTime();
      return sortDir === 'asc' ? ta - tb : tb - ta;
    });
  }, [records, modeFilter, riskFilter, sortField, sortDir]);

  const toggleSort = (field: SortField) => {
    if (sortField === field) {
      setSortDir((prev) => (prev === 'desc' ? 'asc' : 'desc'));
    } else {
      setSortField(field);
      setSortDir('desc');
    }
  };

  const columns: TableColumn<SessionPredictionRecord>[] = [
    {
      key: 'timestamp',
      header: 'Timestamp',
      render: (r) => (
        <span className="font-mono tabular-nums text-xs text-slate-700">
          {new Date(r.timestamp).toLocaleTimeString([], {
            hour: '2-digit',
            minute: '2-digit',
            second: '2-digit',
          })}
        </span>
      ),
    },
    {
      key: 'mode',
      header: 'Mode',
      render: (r) => (
        <StatusTag
          tone={r.mode === 'LIVE' ? 'low' : 'medium'}
          label={
            r.mode === 'LIVE'
              ? 'LIVE'
              : r.demoType === 'canonical_sample'
                ? 'DEMO · Canonical Sample'
                : 'DEMO · Preview'
          }
        />
      ),
    },
    {
      key: 'context',
      header: 'Loan Context',
      render: (r) => (
        <span className="text-xs text-slate-600">
          Grade {r.loanGrade} · {r.loanIntent}
        </span>
      ),
    },
    {
      key: 'probability',
      header: 'Default Probability',
      align: 'right',
      render: (r) =>
        r.defaultProbability !== null ? `${(r.defaultProbability * 100).toFixed(4)}%` : 'Not scored',
    },
    {
      key: 'threshold',
      header: 'Threshold',
      align: 'right',
      render: (r) => `${(r.decisionThreshold * 100).toFixed(2)}%`,
    },
    {
      key: 'risk',
      header: 'Risk Classification',
      render: (r) =>
        r.riskLevel ? (
          <RiskBadge riskLevel={r.riskLevel} />
        ) : (
          <StatusTag tone="neutral" label="Non-Predictive Preview" />
        ),
    },
  ];

  return (
    <div className="space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-slate-900">Prediction History</h1>
          <p className="text-sm text-slate-600 mt-1">
            Ephemeral session-only audit log of assessments run in this browser tab. Records are held
            in memory only and are not persisted in a database.
          </p>
        </div>

        {records.length > 0 && (
          <Button variant="danger" size="sm" onClick={() => setConfirmClearOpen(true)}>
            <Trash2 className="w-3.5 h-3.5" aria-hidden="true" />
            <span>Clear Session History</span>
          </Button>
        )}
      </div>

      {records.length === 0 ? (
        <EmptyState
          title="No predictions in this session yet"
          description="Run an assessment in LIVE mode or preview the canonical repository sample in DEMO mode to populate your current session history."
          action={
            <Button variant="primary" onClick={() => onNavigate('assessment')}>
              Go to Credit Assessment
            </Button>
          }
        />
      ) : (
        <Card>
          <CardHeader
            title={`Session Assessments (${filteredAndSorted.length} of ${records.length})`}
            subtitle="Customer PII is omitted; only timestamps, non-identifying loan metadata, probabilities, thresholds, and modes are recorded."
            action={
              <div className="flex flex-wrap items-center gap-2">
                <select
                  aria-label="Filter by mode"
                  value={modeFilter}
                  onChange={(e) => setModeFilter(e.target.value as ModeFilter)}
                  className="rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-800 focus:outline-none focus-visible:ring-2 focus-visible:ring-[#1D4ED8]"
                >
                  <option value="ALL">All Modes</option>
                  <option value="LIVE">LIVE Only</option>
                  <option value="DEMO">DEMO Only</option>
                </select>

                <select
                  aria-label="Filter by risk level"
                  value={riskFilter}
                  onChange={(e) => setRiskFilter(e.target.value as RiskFilter)}
                  className="rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-800 focus:outline-none focus-visible:ring-2 focus-visible:ring-[#1D4ED8]"
                >
                  <option value="ALL">All Risk Levels</option>
                  <option value="LOW_RISK">LOW_RISK</option>
                  <option value="HIGH_RISK">HIGH_RISK</option>
                </select>

                <Button
                  variant="secondary"
                  size="sm"
                  onClick={() => toggleSort('timestamp')}
                >
                  <ArrowUpDown className="w-3.5 h-3.5" aria-hidden="true" />
                  <span>Time ({sortField === 'timestamp' ? sortDir.toUpperCase() : '—'})</span>
                </Button>

                <Button
                  variant="secondary"
                  size="sm"
                  onClick={() => toggleSort('probability')}
                >
                  <ArrowUpDown className="w-3.5 h-3.5" aria-hidden="true" />
                  <span>Prob ({sortField === 'probability' ? sortDir.toUpperCase() : '—'})</span>
                </Button>
              </div>
            }
          />
          <DataTable
            columns={columns}
            rows={filteredAndSorted}
            rowKey={(r) => r.id}
            emptyMessage="No session records match the selected filters."
          />
        </Card>
      )}

      <Modal
        open={confirmClearOpen}
        title="Clear Session Prediction History?"
        onClose={() => setConfirmClearOpen(false)}
        footer={
          <>
            <Button variant="secondary" size="sm" onClick={() => setConfirmClearOpen(false)}>
              Cancel
            </Button>
            <Button
              variant="danger"
              size="sm"
              onClick={() => {
                onClearHistory();
                setConfirmClearOpen(false);
              }}
            >
              Confirm Clear
            </Button>
          </>
        }
      >
        This will remove all {records.length} in-memory assessment record
        {records.length === 1 ? '' : 's'} from this browser session. Server-side logs and canonical
        reports are unaffected.
      </Modal>
    </div>
  );
}
