import { useAuthStore } from '@/store/auth';
import { ENDPOINTS } from '@/api/endpoints';
import {
  ApiError,
  type AlertFiltersInput,
  type AlertListResponse,
  type Alert,
  type LoginResponse,
  type ModelVersionInfo,
  type RollbackResponse,
  type ScoresLiveEvent,
  type StatsResponse,
} from '@/api/types';

const HTTP_UNAUTHORIZED = 401;
const SSE_DATA_PREFIX = 'data: ';
const SSE_COMMENT_PREFIX = ':';
const SSE_EVENT_DELIMITER = '\n\n';

async function _readError(response: Response): Promise<string> {
  try {
    const body = (await response.json()) as { detail?: string };
    return body.detail ?? response.statusText;
  } catch {
    return response.statusText;
  }
}

export async function apiFetch<T>(path: string, init: RequestInit = {}): Promise<T> {
  const headers = new Headers(init.headers);
  const token = useAuthStore.getState().token;
  if (token !== null) {
    headers.set('Authorization', `Bearer ${token}`);
  }
  if (init.body !== undefined && init.body !== null && !headers.has('Content-Type')) {
    headers.set('Content-Type', 'application/json');
  }
  const response = await fetch(path, { ...init, headers });
  if (response.status === HTTP_UNAUTHORIZED) {
    useAuthStore.getState().logout();
    throw new ApiError('unauthorized', HTTP_UNAUTHORIZED);
  }
  if (!response.ok) {
    throw new ApiError(await _readError(response), response.status);
  }
  return (await response.json()) as T;
}

// ── Login (no auth token required) ─────────────────────────────────────

export async function login(username: string, password: string): Promise<LoginResponse> {
  const response = await fetch(ENDPOINTS.login, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ username, password }),
  });
  if (!response.ok) {
    throw new ApiError(await _readError(response), response.status);
  }
  return (await response.json()) as LoginResponse;
}

// ── Alerts ──────────────────────────────────────────────────────────────

function _toQueryString(filters: AlertFiltersInput): string {
  const params = new URLSearchParams();
  for (const [key, value] of Object.entries(filters)) {
    if (value !== undefined && value !== null && value !== '') {
      params.set(key, String(value));
    }
  }
  const qs = params.toString();
  return qs.length === 0 ? '' : `?${qs}`;
}

export async function listAlerts(filters: AlertFiltersInput = {}): Promise<AlertListResponse> {
  return apiFetch<AlertListResponse>(`${ENDPOINTS.alerts}${_toQueryString(filters)}`);
}

export async function getAlert(alertId: string): Promise<Alert> {
  return apiFetch<Alert>(ENDPOINTS.alertDetail(alertId));
}

export async function submitFeedback(
  alertId: string,
  label: 'real' | 'false' | 'ignore',
): Promise<Alert> {
  return apiFetch<Alert>(ENDPOINTS.alertFeedback(alertId), {
    method: 'POST',
    body: JSON.stringify({ label }),
  });
}

// ── Stats ───────────────────────────────────────────────────────────────

export async function getStats(): Promise<StatsResponse> {
  return apiFetch<StatsResponse>(ENDPOINTS.stats);
}

// ── Model versions ──────────────────────────────────────────────────────

export async function listVersions(): Promise<ModelVersionInfo[]> {
  return apiFetch<ModelVersionInfo[]>(ENDPOINTS.modelVersions);
}

export async function rollbackModel(version: string): Promise<RollbackResponse> {
  return apiFetch<RollbackResponse>(ENDPOINTS.modelRollback, {
    method: 'POST',
    body: JSON.stringify({ version, confirm: true }),
  });
}

// ── SSE: scores/live ────────────────────────────────────────────────────

export interface StreamScoresCallbacks {
  onData: (event: ScoresLiveEvent) => void;
  onHeartbeat?: () => void;
  onError: (err: Error) => void;
}

export type StreamCancel = () => void;

interface StreamScoresOptions {
  fetchImpl?: typeof fetch;
}

function _parseSseChunk(chunk: string, callbacks: StreamScoresCallbacks): void {
  const trimmed = chunk.trimEnd();
  if (trimmed.length === 0) {
    return;
  }
  if (trimmed.startsWith(SSE_COMMENT_PREFIX)) {
    callbacks.onHeartbeat?.();
    return;
  }
  if (trimmed.startsWith(SSE_DATA_PREFIX)) {
    const json = trimmed.slice(SSE_DATA_PREFIX.length);
    try {
      const parsed = JSON.parse(json) as ScoresLiveEvent;
      callbacks.onData(parsed);
    } catch (err) {
      callbacks.onError(err instanceof Error ? err : new Error('parse failed'));
    }
  }
}

export function streamScores(
  callbacks: StreamScoresCallbacks,
  options: StreamScoresOptions = {},
): StreamCancel {
  const controller = new AbortController();
  const fetchImpl = options.fetchImpl ?? fetch;

  const run = async (): Promise<void> => {
    const token = useAuthStore.getState().token;
    if (token === null) {
      callbacks.onError(new ApiError('no auth token', HTTP_UNAUTHORIZED));
      return;
    }
    let response: Response;
    try {
      response = await fetchImpl(ENDPOINTS.scoresLive, {
        headers: { Authorization: `Bearer ${token}` },
        signal: controller.signal,
      });
    } catch (err) {
      if (err instanceof Error && err.name === 'AbortError') {
        return;
      }
      callbacks.onError(err instanceof Error ? err : new Error('fetch failed'));
      return;
    }
    if (response.status === HTTP_UNAUTHORIZED) {
      useAuthStore.getState().logout();
      callbacks.onError(new ApiError('unauthorized', HTTP_UNAUTHORIZED));
      return;
    }
    if (!response.ok || response.body === null) {
      callbacks.onError(new ApiError(`stream open failed: ${response.status}`, response.status));
      return;
    }
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = '';
    try {
      for (;;) {
        const { value, done } = await reader.read();
        if (done) {
          return;
        }
        buffer += decoder.decode(value, { stream: true });
        let delim = buffer.indexOf(SSE_EVENT_DELIMITER);
        while (delim >= 0) {
          const chunk = buffer.slice(0, delim);
          buffer = buffer.slice(delim + SSE_EVENT_DELIMITER.length);
          _parseSseChunk(chunk, callbacks);
          delim = buffer.indexOf(SSE_EVENT_DELIMITER);
        }
      }
    } catch (err) {
      if (err instanceof Error && err.name === 'AbortError') {
        return;
      }
      callbacks.onError(err instanceof Error ? err : new Error('stream read failed'));
    }
  };

  void run();
  return () => {
    controller.abort();
  };
}
