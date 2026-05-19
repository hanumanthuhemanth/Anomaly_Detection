interface FunnelBreakdownProps {
  breakdown: Record<string, number>;
}

function _formatDeviation(value: number): string {
  const sign = value > 0 ? '+' : '';
  return `${sign}${value.toFixed(2)}σ`;
}

export function FunnelBreakdown({ breakdown }: FunnelBreakdownProps): JSX.Element | null {
  const entries = Object.entries(breakdown).sort(
    (a, b) => Math.abs(b[1]) - Math.abs(a[1]),
  );
  if (entries.length === 0) {
    return null;
  }
  const maxAbs = Math.max(...entries.map(([, value]) => Math.abs(value)), 1);

  return (
    <div data-testid="funnel-breakdown" className="space-y-2">
      {entries.map(([name, value]) => {
        const pct = Math.min(100, (Math.abs(value) / maxAbs) * 100);
        const positive = value >= 0;
        const barColor = positive ? 'bg-red-500' : 'bg-blue-500';
        return (
          <div
            key={name}
            data-testid={`funnel-row-${name}`}
            data-sign={positive ? 'positive' : 'negative'}
            className="text-sm"
          >
            <div className="mb-1 flex items-center justify-between">
              <span className="font-medium text-slate-200">{name}</span>
              <span
                className={positive ? 'text-red-300' : 'text-blue-300'}
                data-testid={`funnel-value-${name}`}
              >
                {_formatDeviation(value)}
              </span>
            </div>
            <div className="h-2 w-full overflow-hidden rounded bg-slate-800">
              <div
                className={`h-full ${barColor}`}
                style={{ width: `${pct.toFixed(1)}%` }}
              />
            </div>
          </div>
        );
      })}
    </div>
  );
}
