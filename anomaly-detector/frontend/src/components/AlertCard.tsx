import { FunnelBreakdown } from '@/components/FunnelBreakdown';
import { useReducedMotion } from '@/hooks/useReducedMotion';
import type { Alert, AlertLabel, AlertSeverity } from '@/api/types';

interface AlertCardProps {
  alert: Alert;
  onFeedback?: (label: AlertLabel) => void | Promise<void>;
  pendingLabel?: AlertLabel | null;
}

const SEVERITY_BADGE: Record<AlertSeverity, string> = {
  HIGH: 'bg-red-900 text-red-200 border-red-700',
  MEDIUM: 'bg-amber-900 text-amber-200 border-amber-700',
  LOW: 'bg-blue-900 text-blue-200 border-blue-700',
};

const FEEDBACK_OPTIONS: { label: AlertLabel; text: string; classes: string }[] = [
  {
    label: 'real',
    text: 'Real',
    classes: 'bg-emerald-700 hover:bg-emerald-600 text-white',
  },
  {
    label: 'false',
    text: 'False',
    classes: 'bg-rose-700 hover:bg-rose-600 text-white',
  },
  {
    label: 'ignore',
    text: 'Ignore',
    classes: 'bg-slate-700 hover:bg-slate-600 text-white',
  },
];

function _formatTimestamp(iso: string): string {
  return new Date(iso).toLocaleString();
}

export function AlertCard({
  alert,
  onFeedback,
  pendingLabel = null,
}: AlertCardProps): JSX.Element {
  const reducedMotion = useReducedMotion();
  const transition = reducedMotion ? '' : 'transition-colors';

  return (
    <article
      data-testid={`alert-${alert.id}`}
      data-severity={alert.severity}
      data-type={alert.type}
      className="space-y-3 rounded-lg border border-slate-800 bg-slate-900 p-4"
    >
      <header className="flex flex-wrap items-baseline gap-3">
        <span
          className={`rounded border px-2 py-0.5 text-xs font-semibold ${SEVERITY_BADGE[alert.severity]}`}
        >
          {alert.severity}
        </span>
        <span className="text-sm text-slate-300">{alert.service}</span>
        <span className="text-xs text-slate-500">{_formatTimestamp(alert.timestamp)}</span>
        <span className="ml-auto text-xs text-slate-500">{alert.type}</span>
      </header>

      <p className="text-sm text-slate-200">{alert.description}</p>

      {alert.type === 'funnel' && alert.funnel_breakdown !== null && (
        <FunnelBreakdown breakdown={alert.funnel_breakdown} />
      )}

      {alert.sample_logs.length > 0 && (
        <details className="text-xs text-slate-300">
          <summary className="cursor-pointer text-slate-400">
            {alert.sample_logs.length} sample log
            {alert.sample_logs.length === 1 ? '' : 's'}
          </summary>
          <pre
            data-testid={`alert-${alert.id}-logs`}
            className="mt-2 max-h-48 overflow-auto whitespace-pre-wrap break-words rounded bg-slate-950 p-2 text-slate-300"
          >
            {alert.sample_logs.join('\n')}
          </pre>
        </details>
      )}

      {onFeedback !== undefined && (
        <div className="flex gap-2" role="group" aria-label="Mark alert">
          {FEEDBACK_OPTIONS.map((opt) => {
            const isPending = pendingLabel === opt.label;
            const isSelected = alert.label === opt.label;
            return (
              <button
                key={opt.label}
                type="button"
                disabled={pendingLabel !== null}
                onClick={() => {
                  void onFeedback(opt.label);
                }}
                aria-pressed={isSelected}
                data-testid={`alert-${alert.id}-${opt.label}`}
                className={`flex-1 rounded px-2 py-1 text-xs font-medium ${transition} ${
                  isSelected ? 'ring-2 ring-emerald-400' : ''
                } ${opt.classes} disabled:opacity-50`}
              >
                {isPending ? '…' : opt.text}
              </button>
            );
          })}
        </div>
      )}
    </article>
  );
}
