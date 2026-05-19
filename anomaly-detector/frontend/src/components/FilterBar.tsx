import type { AlertFiltersInput, AlertLabel, AlertSeverity, AlertType } from '@/api/types';

interface FilterBarProps {
  filters: AlertFiltersInput;
  onChange: (next: AlertFiltersInput) => void;
}

const SEVERITIES: AlertSeverity[] = ['HIGH', 'MEDIUM', 'LOW'];
const TYPES: AlertType[] = ['log', 'funnel', 'correlated'];
const STATUSES: AlertLabel[] = ['real', 'false', 'ignore'];

function _trimmedOrUndefined(value: string): string | undefined {
  const t = value.trim();
  return t.length === 0 ? undefined : t;
}

export function FilterBar({ filters, onChange }: FilterBarProps): JSX.Element {
  const set = <K extends keyof AlertFiltersInput>(key: K, value: AlertFiltersInput[K]): void => {
    onChange({ ...filters, [key]: value, page: 1 });
  };

  return (
    <div
      data-testid="filter-bar"
      className="flex flex-wrap items-end gap-3 rounded-lg border border-slate-800 bg-slate-900 p-3"
    >
      <label className="flex flex-col text-xs text-slate-300">
        Service
        <input
          type="text"
          value={filters.service ?? ''}
          onChange={(e) => {
            set('service', _trimmedOrUndefined(e.target.value));
          }}
          placeholder="payment-service"
          className="mt-1 w-44 rounded border border-slate-700 bg-slate-800 px-2 py-1 text-sm text-slate-100"
        />
      </label>

      <label className="flex flex-col text-xs text-slate-300">
        Severity
        <select
          value={filters.severity ?? ''}
          onChange={(e) => {
            const v = e.target.value;
            set('severity', v === '' ? undefined : (v as AlertSeverity));
          }}
          className="mt-1 rounded border border-slate-700 bg-slate-800 px-2 py-1 text-sm text-slate-100"
        >
          <option value="">all</option>
          {SEVERITIES.map((s) => (
            <option key={s} value={s}>
              {s}
            </option>
          ))}
        </select>
      </label>

      <label className="flex flex-col text-xs text-slate-300">
        Type
        <select
          value={filters.type ?? ''}
          onChange={(e) => {
            const v = e.target.value;
            set('type', v === '' ? undefined : (v as AlertType));
          }}
          className="mt-1 rounded border border-slate-700 bg-slate-800 px-2 py-1 text-sm text-slate-100"
        >
          <option value="">all</option>
          {TYPES.map((t) => (
            <option key={t} value={t}>
              {t}
            </option>
          ))}
        </select>
      </label>

      <label className="flex flex-col text-xs text-slate-300">
        Status
        <select
          value={filters.status ?? ''}
          onChange={(e) => {
            const v = e.target.value;
            set('status', v === '' ? undefined : (v as AlertLabel));
          }}
          className="mt-1 rounded border border-slate-700 bg-slate-800 px-2 py-1 text-sm text-slate-100"
        >
          <option value="">any</option>
          {STATUSES.map((s) => (
            <option key={s} value={s}>
              {s}
            </option>
          ))}
        </select>
      </label>

      <label className="flex flex-col text-xs text-slate-300">
        From
        <input
          type="datetime-local"
          value={filters.date_from ?? ''}
          onChange={(e) => {
            set('date_from', _trimmedOrUndefined(e.target.value));
          }}
          className="mt-1 rounded border border-slate-700 bg-slate-800 px-2 py-1 text-sm text-slate-100"
        />
      </label>

      <label className="flex flex-col text-xs text-slate-300">
        To
        <input
          type="datetime-local"
          value={filters.date_to ?? ''}
          onChange={(e) => {
            set('date_to', _trimmedOrUndefined(e.target.value));
          }}
          className="mt-1 rounded border border-slate-700 bg-slate-800 px-2 py-1 text-sm text-slate-100"
        />
      </label>
    </div>
  );
}
