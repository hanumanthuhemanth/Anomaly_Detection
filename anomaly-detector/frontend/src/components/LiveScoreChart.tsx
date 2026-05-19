import { useEffect, useRef, useState } from 'react';
import {
  CartesianGrid,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { streamScores, type StreamCancel } from '@/api/client';
import type { ScoresLiveEvent } from '@/api/types';

const ONE_DAY_MS = 24 * 60 * 60 * 1000;
const MAX_POINTS = 24 * 60;
const RECONNECT_DELAYS_MS = [1_000, 2_000, 4_000, 8_000, 16_000, 30_000, 60_000];

export type LiveScorePoint = {
  ts: number;
  log_score: number | null;
  funnel_score: number | null;
};

export type LiveScoreStatus = 'connecting' | 'connected' | 'error';

function _formatTime(ts: number): string {
  return new Date(ts).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
}

export function LiveScoreChart(): JSX.Element {
  const [points, setPoints] = useState<LiveScorePoint[]>([]);
  const [status, setStatus] = useState<LiveScoreStatus>('connecting');
  const [logThreshold, setLogThreshold] = useState<number>(0.85);
  const [funnelThreshold, setFunnelThreshold] = useState<number>(0.85);

  const pointsRef = useRef<LiveScorePoint[]>([]);
  const cancelRef = useRef<StreamCancel | null>(null);
  const reconnectIdx = useRef<number>(0);
  const reconnectTimer = useRef<number | null>(null);
  const mounted = useRef<boolean>(true);

  useEffect(() => {
    mounted.current = true;

    const handleData = (event: ScoresLiveEvent): void => {
      if (!mounted.current) {
        return;
      }
      reconnectIdx.current = 0;
      setStatus('connected');
      setLogThreshold(event.log_threshold);
      setFunnelThreshold(event.funnel_threshold);
      const ts = new Date(event.ts).getTime();
      pointsRef.current.push({
        ts,
        log_score: event.log_score,
        funnel_score: event.funnel_score,
      });
      const cutoff = ts - ONE_DAY_MS;
      while (pointsRef.current.length > 0 && (pointsRef.current[0]?.ts ?? 0) < cutoff) {
        pointsRef.current.shift();
      }
      if (pointsRef.current.length > MAX_POINTS) {
        pointsRef.current = pointsRef.current.slice(-MAX_POINTS);
      }
      setPoints([...pointsRef.current]);
    };

    const connect = (): void => {
      if (!mounted.current) {
        return;
      }
      cancelRef.current = streamScores({
        onData: handleData,
        onError: () => {
          if (!mounted.current) {
            return;
          }
          setStatus('error');
          scheduleReconnect();
        },
      });
    };

    const scheduleReconnect = (): void => {
      if (!mounted.current) {
        return;
      }
      const idx = Math.min(reconnectIdx.current, RECONNECT_DELAYS_MS.length - 1);
      const delay = RECONNECT_DELAYS_MS[idx] ?? RECONNECT_DELAYS_MS[RECONNECT_DELAYS_MS.length - 1];
      reconnectIdx.current += 1;
      reconnectTimer.current = window.setTimeout(() => {
        connect();
      }, delay);
    };

    connect();

    return () => {
      mounted.current = false;
      cancelRef.current?.();
      if (reconnectTimer.current !== null) {
        window.clearTimeout(reconnectTimer.current);
      }
    };
  }, []);

  return (
    <div
      data-testid="live-score-chart"
      data-status={status}
      className="h-72 w-full rounded-lg border border-slate-800 bg-slate-900 p-4"
    >
      <div className="mb-2 flex items-center justify-between">
        <h2 className="text-sm font-medium text-slate-200">Live anomaly scores</h2>
        <span
          className={
            status === 'connected'
              ? 'text-xs text-emerald-400'
              : status === 'connecting'
                ? 'text-xs text-slate-400'
                : 'text-xs text-red-400'
          }
        >
          {status}
        </span>
      </div>
      <ResponsiveContainer width="100%" height="85%">
        <LineChart data={points} margin={{ top: 8, right: 16, left: 0, bottom: 0 }}>
          <CartesianGrid stroke="#1f2937" strokeDasharray="4 4" />
          <XAxis
            dataKey="ts"
            tickFormatter={_formatTime}
            stroke="#94a3b8"
            fontSize={11}
            type="number"
            domain={['dataMin', 'dataMax']}
          />
          <YAxis stroke="#94a3b8" fontSize={11} domain={[0, 1]} />
          <Tooltip
            labelFormatter={(label) => _formatTime(Number(label))}
            contentStyle={{
              background: '#0f172a',
              border: '1px solid #334155',
              borderRadius: '6px',
            }}
          />
          <ReferenceLine
            y={logThreshold}
            stroke="#f97316"
            strokeDasharray="4 4"
            label={{ value: 'threshold', position: 'right', fill: '#f97316', fontSize: 10 }}
          />
          <ReferenceLine y={funnelThreshold} stroke="#facc15" strokeDasharray="2 6" />
          <Line
            type="monotone"
            dataKey="log_score"
            stroke="#3b82f6"
            dot={false}
            isAnimationActive={false}
            connectNulls
          />
          <Line
            type="monotone"
            dataKey="funnel_score"
            stroke="#22c55e"
            dot={false}
            isAnimationActive={false}
            connectNulls
          />
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
}
