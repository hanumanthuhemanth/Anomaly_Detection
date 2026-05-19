import { useCallback, useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import { listVersions, rollbackModel } from '@/api/client';
import { ApiError, type ModelVersionInfo } from '@/api/types';

type View =
  | { status: 'loading' }
  | { status: 'error'; message: string }
  | { status: 'success'; versions: ModelVersionInfo[] };

function _formatBytes(n: number): string {
  if (n < 1024) {
    return `${n} B`;
  }
  if (n < 1024 * 1024) {
    return `${(n / 1024).toFixed(1)} KB`;
  }
  if (n < 1024 * 1024 * 1024) {
    return `${(n / (1024 * 1024)).toFixed(1)} MB`;
  }
  return `${(n / (1024 * 1024 * 1024)).toFixed(2)} GB`;
}

export function ModelInfo(): JSX.Element {
  const [view, setView] = useState<View>({ status: 'loading' });
  const [confirmVersion, setConfirmVersion] = useState<string | null>(null);
  const [rollingBack, setRollingBack] = useState<boolean>(false);
  const [actionError, setActionError] = useState<string | null>(null);

  const refresh = useCallback(async (): Promise<void> => {
    setView({ status: 'loading' });
    try {
      const versions = await listVersions();
      setView({ status: 'success', versions });
    } catch (err) {
      const message = err instanceof ApiError ? err.message : 'Model versions unavailable';
      setView({ status: 'error', message });
    }
  }, []);

  useEffect(() => {
    void refresh();
  }, [refresh]);

  const handleConfirm = async (): Promise<void> => {
    if (confirmVersion === null) {
      return;
    }
    setRollingBack(true);
    setActionError(null);
    try {
      await rollbackModel(confirmVersion);
      setConfirmVersion(null);
      await refresh();
    } catch (err) {
      const message = err instanceof ApiError ? err.message : 'Rollback failed';
      setActionError(message);
    } finally {
      setRollingBack(false);
    }
  };

  return (
    <div className="space-y-4">
      <Link to="/dashboard" className="inline-block text-sm text-slate-400 hover:text-slate-200">
        ← Back to dashboard
      </Link>

      <h1 className="text-lg font-semibold text-slate-100">Model versions</h1>

      {view.status === 'loading' && (
        <div
          data-testid="model-info-loading"
          className="h-48 animate-pulse rounded-lg border border-slate-800 bg-slate-900"
        />
      )}

      {view.status === 'error' && (
        <div
          data-testid="model-info-error"
          role="alert"
          className="rounded-lg border border-red-900 bg-red-950 p-3 text-sm text-red-300"
        >
          {view.message}
        </div>
      )}

      {view.status === 'success' && view.versions.length === 0 && (
        <div className="rounded-lg border border-slate-800 bg-slate-900 p-6 text-center text-sm text-slate-400">
          No model versions yet — the trainer has not produced a build.
        </div>
      )}

      {view.status === 'success' && view.versions.length > 0 && (
        <table
          data-testid="model-versions-table"
          className="w-full overflow-hidden rounded-lg border border-slate-800 bg-slate-900 text-sm"
        >
          <thead className="bg-slate-800 text-xs uppercase text-slate-400">
            <tr>
              <th className="px-3 py-2 text-left">Name</th>
              <th className="px-3 py-2 text-left">Modified</th>
              <th className="px-3 py-2 text-right">Size</th>
              <th className="px-3 py-2 text-center">Status</th>
              <th className="px-3 py-2 text-right">Actions</th>
            </tr>
          </thead>
          <tbody>
            {view.versions.map((v) => (
              <tr
                key={v.name}
                data-testid={`model-row-${v.name}`}
                className="border-t border-slate-800"
              >
                <td className="px-3 py-2 font-mono text-slate-200">{v.name}</td>
                <td className="px-3 py-2 text-slate-400">{new Date(v.mtime).toLocaleString()}</td>
                <td className="px-3 py-2 text-right text-slate-400">{_formatBytes(v.size_bytes)}</td>
                <td className="px-3 py-2 text-center">
                  {v.is_current ? (
                    <span className="rounded bg-emerald-900 px-2 py-0.5 text-xs text-emerald-300">
                      current
                    </span>
                  ) : (
                    <span className="text-xs text-slate-500">—</span>
                  )}
                </td>
                <td className="px-3 py-2 text-right">
                  <button
                    type="button"
                    disabled={v.is_current}
                    data-testid={`rollback-${v.name}`}
                    onClick={() => {
                      setActionError(null);
                      setConfirmVersion(v.name);
                    }}
                    className="rounded border border-slate-700 px-2 py-0.5 text-xs hover:bg-slate-800 disabled:opacity-30"
                  >
                    Rollback
                  </button>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      )}

      {confirmVersion !== null && (
        <div
          role="dialog"
          aria-modal="true"
          aria-labelledby="rollback-modal-title"
          data-testid="rollback-modal"
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/70"
        >
          <div className="w-full max-w-md space-y-3 rounded-lg border border-slate-700 bg-slate-900 p-5 shadow-xl">
            <h2 id="rollback-modal-title" className="text-base font-semibold text-slate-100">
              Roll back to {confirmVersion}?
            </h2>
            <p className="text-sm text-slate-300">
              This swaps the in-memory model atomically. If the load fails the
              detector will revert to the previously active version and report
              an error.
            </p>
            {actionError !== null && (
              <p role="alert" className="text-sm text-red-400">
                {actionError}
              </p>
            )}
            <div className="flex justify-end gap-2 pt-2">
              <button
                type="button"
                disabled={rollingBack}
                onClick={() => {
                  setConfirmVersion(null);
                }}
                className="rounded border border-slate-700 px-3 py-1 text-sm hover:bg-slate-800 disabled:opacity-30"
              >
                Cancel
              </button>
              <button
                type="button"
                data-testid="rollback-confirm"
                disabled={rollingBack}
                onClick={() => {
                  void handleConfirm();
                }}
                className="rounded bg-amber-600 px-3 py-1 text-sm font-medium text-white hover:bg-amber-500 disabled:opacity-50"
              >
                {rollingBack ? 'Rolling back…' : 'Roll back'}
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
