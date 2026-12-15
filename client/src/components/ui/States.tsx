import type { ReactNode } from 'react';
import { AlertCircle, Inbox, Loader2 } from 'lucide-react';
import { Button } from './Button';

interface LoadingStateProps {
  message?: string;
}

export function LoadingState({ message = 'Loading analytics data...' }: LoadingStateProps) {
  return (
    <div
      className="bg-white border border-slate-200 rounded-xl p-8 flex flex-col items-center justify-center gap-3 text-center"
      role="status"
      aria-live="polite"
    >
      <Loader2 className="w-6 h-6 text-[#1D4ED8] animate-spin" aria-hidden="true" />
      <p className="text-sm font-medium text-slate-700">{message}</p>
      <div className="w-full max-w-md space-y-2 mt-2" aria-hidden="true">
        <div className="h-3 rounded bg-slate-100 w-full" />
        <div className="h-3 rounded bg-slate-100 w-4/5 mx-auto" />
      </div>
    </div>
  );
}

interface ErrorStateProps {
  title?: string;
  message: string;
  onRetry?: () => void;
}

export function ErrorState({
  title = 'Unable to complete request',
  message,
  onRetry,
}: ErrorStateProps) {
  return (
    <div
      className="rounded-xl border border-[#FECACA] bg-[#FEF2F2] p-5 flex flex-col sm:flex-row items-start justify-between gap-4"
      role="alert"
    >
      <div className="flex items-start gap-3">
        <AlertCircle className="w-5 h-5 text-[#B91C1C] shrink-0 mt-0.5" aria-hidden="true" />
        <div>
          <h3 className="text-sm font-semibold text-[#991B1B]">{title}</h3>
          <p className="text-sm text-[#7F1D1D] mt-1 leading-relaxed">{message}</p>
        </div>
      </div>
      {onRetry && (
        <Button variant="secondary" size="sm" onClick={onRetry}>
          Retry
        </Button>
      )}
    </div>
  );
}

interface EmptyStateProps {
  title: string;
  description: string;
  action?: ReactNode;
}

export function EmptyState({ title, description, action }: EmptyStateProps) {
  return (
    <div className="bg-white border border-slate-200 rounded-xl p-8 sm:p-10 text-center flex flex-col items-center gap-3">
      <div className="h-11 w-11 rounded-lg bg-slate-100 border border-slate-200 flex items-center justify-center text-slate-500">
        <Inbox className="w-5 h-5" aria-hidden="true" />
      </div>
      <div className="max-w-md">
        <h3 className="text-base font-semibold text-slate-900">{title}</h3>
        <p className="text-sm text-slate-500 mt-1 leading-relaxed">{description}</p>
      </div>
      {action && <div className="mt-1">{action}</div>}
    </div>
  );
}
