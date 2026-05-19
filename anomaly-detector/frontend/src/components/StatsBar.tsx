import { useEffect, useRef, useState } from 'react';
import { getStats } from '@/api/client';
import { ApiError, type StatsResponse } from '@/api/types';

const REFRESH_INTERVAL_MS = 30_000;

type ViewState =
  | { status: 'loading' }
  | { status: 'error'; message: string }
  | { status: 'success'; stats: StatsResponse };

type Trend = 'up' | 'down' | 'flat';

function _trend(previous: number | null, current: number): Trend {
  if (previous === null) {
    return 'flat';
  }
  if (current > previous) {
    return 'up';
  }
  if (current < previous) {
    return 'down';
  }
  return 'flat';
}

function _trendArrow(trend: Trend): string {
  return trend === 'up' ? '↑' : trend === 'down' ? '↓' : '→';
}

function _trendClass(trend: Trend): string {
  return trend === 'up' ? 'text-red-400' : trend === 'down' ? 'text-emerald-400' : 'text-slate-400';
}

interface StatCardProps {
  label: string;
  value: string;
  hint?: string;
  trend?: Trend;
}

function _StatCard({ label, value, hint, trend }: StatCardProps): JSX.Element {
  return (
    <div className="flex flex-col rounded-lg border border-slate-800 bg-slate-900 p-3">
      <span className="text-xs uppercase tracking-wide text-slate-500">{label}</span>
      <span className="mt-1 flex items-baseline gap-1 text-2xl font-semibold text-slate-100">
        {value}
        {trend !== undefined && <span className={`text-sm ${_trendClass(trend)}`}>{_trendArrow(trend)}</span>}
      </span>
      {hint !== undefined && <span className="mt-0.5 text-xs text-slate-400">{hint}</span>}
    </div>
  );
}

export function StatsBar(): JSX.Element {
  const [view, setView] = useState<ViewState>({ status: 'loading' });
  const previousFalseRate = useRef<number | null>(null);
  const mounted = useRef<boolean>(true);
  const timer = useRef<number | null>(null);

  useEffect(() => {
    mounted.current = true;

    const tick = async (): Promise<void> => {
      try {
        const stats = await getStats();
        if (!mounted.current) {
          return;
        }
        setView({ status: 'success', stats });
        previousFalseRate.current = stats.false_alarm_rate;
      } catch (err) {
        if (!mounted.current) {
          return;
        }
        const message =
          err instanceof ApiError ? err.message : 'Stats unavailable — retrying…';
        setView({ status: 'error', message });
      }
    };

    void tick();
    timer.current = window.setInterval(() => {
      void tick();
    }, REFRESH_INTERVAL_MS);

    return () => {
      mounted.current = false;
      if (timer.current !== null) {
        window.clearInterval(timer.current);
      }
    };
  }, []);

  if (view.status === 'loading') {
    return (
      <div
        data-testid="stats-bar"
        data-status="loading"
        className="grid grid-cols-2 gap-3 md:grid-cols-5"
      >
        {Array.from({ length: 5 }, (_, i) => i).map((i) => (
          <div
            key={i}
            className="h-20 animate-pulse rounded-lg border border-slate-800 bg-slate-900"
          />
        ))}
      </div>
    );
  }

  if (view.status === 'error') {
    return (
      <div
        data-testid="stats-bar"
        data-status="error"
        role="alert"
        className="rounded-lg border border-red-900 bg-red-950 p-3 text-sm text-red-300"
      >
        {view.message}
      </div>
    );
  }

  const { stats } = view;
  const trend = _trend(previousFalseRate.current, stats.false_alarm_rate);
  const ratePct = `${(stats.false_alarm_rate * 100).toFixed(1)}%`;
  const retrain = stats.last_retrain_ts ? new Date(stats.last_retrain_ts).toLocaleString() : '—';

  return (
    <div
      data-testid="stats-bar"
      data-status="success"
      className="grid grid-cols-2 gap-3 md:grid-cols-5"
    >
      <_StatCard label="Today" value={String(stats.today_total)} hint="total alerts" />
      <_StatCard label="Real" value={String(stats.today_real)} hint="confirmed" />
      <_StatCard label="False" value={String(stats.today_false)} hint="rejected" />
      <_StatCard label="False-alarm" value={ratePct} trend={trend} hint="of labeled" />
      <_StatCard label="Model" value={stats.model_version} hint={`retrained ${retrain}`} />
    </div>
  );
}
