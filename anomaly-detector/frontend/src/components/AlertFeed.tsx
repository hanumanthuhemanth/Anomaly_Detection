import { useCallback, useEffect, useMemo, useState } from 'react';
import { useSearchParams } from 'react-router-dom';
import { AlertCard } from '@/components/AlertCard';
import { FilterBar } from '@/components/FilterBar';
import { listAlerts, submitFeedback } from '@/api/client';
import { useDebouncedValue } from '@/hooks/useDebouncedValue';
import {
  ApiError,
  type Alert,
  type AlertFiltersInput,
  type AlertLabel,
  type AlertListResponse,
  type AlertSeverity,
  type AlertType,
} from '@/api/types';

const PAGE_SIZE = 20;
const FILTER_DEBOUNCE_MS = 300;

const SEVERITY_VALUES = new Set<AlertSeverity>(['HIGH', 'MEDIUM', 'LOW']);
const TYPE_VALUES = new Set<AlertType>(['log', 'funnel', 'correlated']);
const STATUS_VALUES = new Set<AlertLabel>(['real', 'false', 'ignore']);

type FeedView =
  | { status: 'loading' }
  | { status: 'error'; message: string }
  | { status: 'success'; data: AlertListResponse };

function _readFilters(params: URLSearchParams): AlertFiltersInput {
  const filters: AlertFiltersInput = {};
  const service = params.get('service');
  if (service !== null && service.length > 0) {
    filters.service = service;
  }
  const severity = params.get('severity');
  if (severity !== null && SEVERITY_VALUES.has(severity as AlertSeverity)) {
    filters.severity = severity as AlertSeverity;
  }
  const type = params.get('type');
  if (type !== null && TYPE_VALUES.has(type as AlertType)) {
    filters.type = type as AlertType;
  }
  const status = params.get('status');
  if (status !== null && STATUS_VALUES.has(status as AlertLabel)) {
    filters.status = status as AlertLabel;
  }
  const dateFrom = params.get('date_from');
  if (dateFrom !== null && dateFrom.length > 0) {
    filters.date_from = dateFrom;
  }
  const dateTo = params.get('date_to');
  if (dateTo !== null && dateTo.length > 0) {
    filters.date_to = dateTo;
  }
  const page = params.get('page');
  if (page !== null && /^\d+$/.test(page)) {
    filters.page = Number(page);
  }
  return filters;
}

function _writeFilters(filters: AlertFiltersInput): URLSearchParams {
  const next = new URLSearchParams();
  for (const [key, value] of Object.entries(filters)) {
    if (value !== undefined && value !== null && value !== '') {
      next.set(key, String(value));
    }
  }
  return next;
}

export function AlertFeed(): JSX.Element {
  const [params, setParams] = useSearchParams();
  const filters = useMemo(() => _readFilters(params), [params]);
  const debouncedFilters = useDebouncedValue(filters, FILTER_DEBOUNCE_MS);
  const page = filters.page ?? 1;
  const [view, setView] = useState<FeedView>({ status: 'loading' });
  const [pending, setPending] = useState<{ id: string; label: AlertLabel } | null>(null);

  useEffect(() => {
    let cancelled = false;
    const run = async (): Promise<void> => {
      setView({ status: 'loading' });
      try {
        const data = await listAlerts({
          ...debouncedFilters,
          page,
          limit: PAGE_SIZE,
        });
        if (!cancelled) {
          setView({ status: 'success', data });
        }
      } catch (err) {
        if (cancelled) {
          return;
        }
        const message = err instanceof ApiError ? err.message : 'Alerts unavailable';
        setView({ status: 'error', message });
      }
    };
    void run();
    return () => {
      cancelled = true;
    };
  }, [debouncedFilters, page]);

  const onFilterChange = useCallback(
    (next: AlertFiltersInput) => {
      setParams(_writeFilters(next));
    },
    [setParams],
  );

  const setPage = useCallback(
    (n: number) => {
      setParams(_writeFilters({ ...filters, page: n }));
    },
    [filters, setParams],
  );

  const onFeedback = useCallback(
    async (alertId: string, label: AlertLabel): Promise<void> => {
      if (view.status !== 'success') {
        return;
      }
      const previous = view.data;
      setPending({ id: alertId, label });
      // Optimistic: replace the alert's label in the visible list.
      const optimisticItems = previous.items.map<Alert>((a) =>
        a.id === alertId ? { ...a, label } : a,
      );
      setView({ status: 'success', data: { ...previous, items: optimisticItems } });
      try {
        const updated = await submitFeedback(alertId, label);
        setView((current) =>
          current.status === 'success'
            ? {
                status: 'success',
                data: {
                  ...current.data,
                  items: current.data.items.map((a) => (a.id === alertId ? updated : a)),
                },
              }
            : current,
        );
      } catch {
        // Revert on failure.
        setView({ status: 'success', data: previous });
      } finally {
        setPending(null);
      }
    },
    [view],
  );

  return (
    <div className="space-y-3">
      <FilterBar filters={filters} onChange={onFilterChange} />

      {view.status === 'loading' && (
        <div data-testid="alert-feed-loading" className="space-y-2">
          {[0, 1, 2].map((i) => (
            <div key={i} className="h-24 animate-pulse rounded-lg border border-slate-800 bg-slate-900" />
          ))}
        </div>
      )}

      {view.status === 'error' && (
        <div
          data-testid="alert-feed-error"
          role="alert"
          className="rounded-lg border border-red-900 bg-red-950 p-3 text-sm text-red-300"
        >
          {view.message}
        </div>
      )}

      {view.status === 'success' && view.data.items.length === 0 && (
        <div
          data-testid="alert-feed-empty"
          className="rounded-lg border border-slate-800 bg-slate-900 p-6 text-center text-sm text-slate-400"
        >
          No alerts match your filters.
        </div>
      )}

      {view.status === 'success' && view.data.items.length > 0 && (
        <>
          <ul data-testid="alert-feed" className="space-y-3">
            {view.data.items.map((alert) => (
              <li key={alert.id}>
                <AlertCard
                  alert={alert}
                  onFeedback={(label) => onFeedback(alert.id, label)}
                  pendingLabel={pending !== null && pending.id === alert.id ? pending.label : null}
                />
              </li>
            ))}
          </ul>

          <nav
            data-testid="alert-feed-pagination"
            className="flex items-center justify-between rounded-lg border border-slate-800 bg-slate-900 px-3 py-2 text-sm text-slate-300"
          >
            <span>
              Page {view.data.page} · {view.data.total} total
            </span>
            <div className="flex gap-2">
              <button
                type="button"
                disabled={page <= 1}
                onClick={() => {
                  setPage(page - 1);
                }}
                className="rounded border border-slate-700 px-2 py-0.5 hover:bg-slate-800 disabled:opacity-30"
              >
                Prev
              </button>
              <button
                type="button"
                disabled={page * PAGE_SIZE >= view.data.total}
                onClick={() => {
                  setPage(page + 1);
                }}
                className="rounded border border-slate-700 px-2 py-0.5 hover:bg-slate-800 disabled:opacity-30"
              >
                Next
              </button>
            </div>
          </nav>
        </>
      )}
    </div>
  );
}
