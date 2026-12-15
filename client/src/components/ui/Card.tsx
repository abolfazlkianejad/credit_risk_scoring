import type { ReactNode } from 'react';

interface CardProps {
  children: ReactNode;
  className?: string;
}

export function Card({ children, className = '' }: CardProps) {
  return (
    <div
      className={`bg-white border border-slate-200 rounded-xl shadow-[0_1px_2px_rgba(15,23,42,0.04)] ${className}`}
    >
      {children}
    </div>
  );
}

interface CardHeaderProps {
  title: string;
  subtitle?: string;
  action?: ReactNode;
}

export function CardHeader({ title, subtitle, action }: CardHeaderProps) {
  return (
    <div className="flex flex-wrap items-start justify-between gap-3 px-5 py-4 border-b border-slate-100">
      <div className="min-w-0">
        <h2 className="text-base font-semibold text-slate-900 leading-snug">{title}</h2>
        {subtitle && <p className="text-xs text-slate-500 mt-0.5 leading-relaxed">{subtitle}</p>}
      </div>
      {action && <div className="shrink-0">{action}</div>}
    </div>
  );
}

interface MetricCardProps {
  label: string;
  value: string;
  detail?: string;
  tone?: 'neutral' | 'low' | 'medium' | 'high' | 'accent';
  badge?: ReactNode;
}

const TONE_VALUE_COLOR: Record<NonNullable<MetricCardProps['tone']>, string> = {
  neutral: 'text-slate-900',
  low: 'text-[#15803D]',
  medium: 'text-[#B45309]',
  high: 'text-[#B91C1C]',
  accent: 'text-[#1D4ED8]',
};

export function MetricCard({
  label,
  value,
  detail,
  tone = 'neutral',
  badge,
}: MetricCardProps) {
  return (
    <div className="bg-white border border-slate-200 rounded-xl p-4 sm:p-5 shadow-[0_1px_2px_rgba(15,23,42,0.04)] flex flex-col justify-between gap-2">
      <div className="flex items-start justify-between gap-2">
        <span className="text-xs font-medium text-slate-500 leading-snug">{label}</span>
        {badge}
      </div>
      <div
        className={`text-2xl font-bold tracking-tight tabular-nums leading-tight ${TONE_VALUE_COLOR[tone]}`}
      >
        {value}
      </div>
      {detail && <div className="text-xs text-slate-500 leading-relaxed">{detail}</div>}
    </div>
  );
}
