import { AlertTriangle, CheckCircle2, CloudOff, ShieldAlert, ShieldCheck } from 'lucide-react';
import type { AppMode, RiskLevel } from '../../../../shared/creditRiskSchema';

interface RiskBadgeProps {
  riskLevel: RiskLevel;
}

export function RiskBadge({ riskLevel }: RiskBadgeProps) {
  const isHigh = riskLevel === 'HIGH_RISK';
  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded-md border px-2.5 py-1 text-xs font-semibold whitespace-nowrap shrink-0 ${
        isHigh
          ? 'bg-[#FEF2F2] text-[#B91C1C] border-[#FECACA]'
          : 'bg-[#F0FDF4] text-[#15803D] border-[#BBF7D0]'
      }`}
    >
      {isHigh ? (
        <ShieldAlert className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
      ) : (
        <ShieldCheck className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
      )}
      <span>{isHigh ? 'HIGH_RISK · Above Cutoff' : 'LOW_RISK · Below Cutoff'}</span>
    </span>
  );
}

interface ModeBadgeProps {
  mode: AppMode;
}

export function ModeBadge({ mode }: ModeBadgeProps) {
  if (mode === 'LIVE') {
    return (
      <span className="inline-flex items-center gap-1.5 rounded-md border border-[#BBF7D0] bg-[#F0FDF4] px-2.5 py-1 text-xs font-semibold text-[#15803D] whitespace-nowrap shrink-0">
        <CheckCircle2 className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
        <span>LIVE · FastAPI Ready</span>
      </span>
    );
  }
  if (mode === 'DEMO') {
    return (
      <span className="inline-flex items-center gap-1.5 rounded-md border border-[#FDE68A] bg-[#FFFBEB] px-2.5 py-1 text-xs font-semibold text-[#B45309] whitespace-nowrap shrink-0">
        <AlertTriangle className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
        <span>DEMO · Non-Live Preview</span>
      </span>
    );
  }
  return (
    <span className="inline-flex items-center gap-1.5 rounded-md border border-[#FECACA] bg-[#FEF2F2] px-2.5 py-1 text-xs font-semibold text-[#B91C1C] whitespace-nowrap shrink-0">
      <CloudOff className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
      <span>UNAVAILABLE · Offline</span>
    </span>
  );
}

interface StatusTagProps {
  tone: 'low' | 'medium' | 'high' | 'neutral' | 'accent';
  label: string;
}

const TAG_STYLES: Record<StatusTagProps['tone'], string> = {
  low: 'bg-[#F0FDF4] text-[#15803D] border-[#BBF7D0]',
  medium: 'bg-[#FFFBEB] text-[#B45309] border-[#FDE68A]',
  high: 'bg-[#FEF2F2] text-[#B91C1C] border-[#FECACA]',
  accent: 'bg-[#EFF6FF] text-[#1D4ED8] border-[#BFDBFE]',
  neutral: 'bg-slate-100 text-slate-700 border-slate-200',
};

export function StatusTag({ tone, label }: StatusTagProps) {
  return (
    <span
      className={`inline-flex items-center rounded-md border px-2 py-0.5 text-xs font-medium whitespace-nowrap shrink-0 ${TAG_STYLES[tone]}`}
    >
      {label}
    </span>
  );
}
