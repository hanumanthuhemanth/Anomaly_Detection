import { useCallback, useEffect, useState } from 'react';
import { Link, useParams } from 'react-router-dom';
import { AlertCard } from '@/components/AlertCard';
import { getAlert, submitFeedback } from '@/api/client';
import { ApiError, type Alert, type AlertLabel } from '@/api/types';

type View =
  | { status: 'loading' }
  | { status: 'error'; message: string }
  | { status: 'success'; alert: Alert };

export function AlertDetail(): JSX.Element {
  const { alertId } = useParams<{ alertId: string }>();
  const [view, setView] = useState<View>({ status: 'loading' });
  const [pending, setPending] = useState<AlertLabel | null>(null);

  useEffect(() => {
    if (alertId === undefined) {
      setView({ status: 'error', message: 'Alert id missing in URL' });
      return undefined;
    }
    let cancelled = false;
    const run = async (): Promise<void> => {
      setView({ status: 'loading' });
      try {
        const alert = await getAlert(alertId);
        if (!cancelled) {
          setView({ status: 'success', alert });
        }
      } catch (err) {
        if (cancelled) {
          return;
        }
        const message = err instanceof ApiError ? err.message : 'Alert unavailable';
        setView({ status: 'error', message });
      }
    };
    void run();
    return () => {
      cancelled = true;
    };
  }, [alertId]);

  const onFeedback = useCallback(
    async (label: AlertLabel): Promise<void> => {
      if (view.status !== 'success') {
        return;
      }
      const previous = view.alert;
      setPending(label);
      setView({ status: 'success', alert: { ...previous, label } });
      try {
        const updated = await submitFeedback(previous.id, label);
        setView({ status: 'success', alert: updated });
      } catch {
        setView({ status: 'success', alert: previous });
      } finally {
        setPending(null);
      }
    },
    [view],
  );

  return (
    <div className="space-y-4">
      <Link
        to="/dashboard"
        className="inline-block text-sm text-slate-400 hover:text-slate-200"
      >
        ← Back to dashboard
      </Link>

      {view.status === 'loading' && (
        <div
          data-testid="alert-detail-loading"
          className="h-48 animate-pulse rounded-lg border border-slate-800 bg-slate-900"
        />
      )}

      {view.status === 'error' && (
        <div
          data-testid="alert-detail-error"
          role="alert"
          className="rounded-lg border border-red-900 bg-red-950 p-3 text-sm text-red-300"
        >
          {view.message}
        </div>
      )}

      {view.status === 'success' && (
        <AlertCard alert={view.alert} onFeedback={onFeedback} pendingLabel={pending} />
      )}
    </div>
  );
}
