import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import {
  apiFetch,
  getAlert,
  getStats,
  listAlerts,
  listVersions,
  login,
  rollbackModel,
  streamScores,
  submitFeedback,
} from '@/api/client';
import { ApiError } from '@/api/types';
import { useAuthStore } from '@/store/auth';

const FUTURE = Math.floor(Date.now() / 1000) + 3600;

beforeEach(() => {
  useAuthStore.setState({ token: null, username: null, expiresAt: null });
});

afterEach(() => {
  vi.restoreAllMocks();
});

function _jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json' },
  });
}

function _mockFetch(handler: (input: RequestInfo, init?: RequestInit) => Response | Promise<Response>): void {
  vi.spyOn(globalThis, 'fetch').mockImplementation((input, init) =>
    Promise.resolve(handler(input as RequestInfo, init)),
  );
}

function _setAuth(token: string): void {
  useAuthStore.getState().login(token, 'admin', FUTURE);
}

describe('apiFetch', () => {
  it('injects Authorization header from the store', async () => {
    _setAuth('jwt-abc');
    const captured: { authorization: string | null } = { authorization: null };
    _mockFetch((_input, init) => {
      const headers = new Headers(init?.headers);
      captured.authorization = headers.get('Authorization');
      return _jsonResponse({ ok: true });
    });
    await apiFetch<{ ok: boolean }>('/dashboard/stats');
    expect(captured.authorization).toBe('Bearer jwt-abc');
  });

  it('omits the header when there is no token', async () => {
    let sentHeader: string | null = null;
    _mockFetch((_input, init) => {
      sentHeader = new Headers(init?.headers).get('Authorization');
      return _jsonResponse({ ok: true });
    });
    await apiFetch<{ ok: boolean }>('/dashboard/stats');
    expect(sentHeader).toBeNull();
  });

  it('sets Content-Type=application/json automatically when body present', async () => {
    _setAuth('jwt-abc');
    let contentType: string | null = null;
    _mockFetch((_input, init) => {
      contentType = new Headers(init?.headers).get('Content-Type');
      return _jsonResponse({ ok: true });
    });
    await apiFetch<{ ok: boolean }>('/dashboard/whatever', {
      method: 'POST',
      body: JSON.stringify({}),
    });
    expect(contentType).toBe('application/json');
  });

  it('401 triggers logout and throws ApiError', async () => {
    _setAuth('jwt-abc');
    _mockFetch(() => _jsonResponse({ detail: 'no' }, 401));
    await expect(apiFetch('/dashboard/stats')).rejects.toBeInstanceOf(ApiError);
    expect(useAuthStore.getState().token).toBeNull();
  });

  it('non-2xx surfaces the detail field in the thrown ApiError', async () => {
    _setAuth('jwt-abc');
    _mockFetch(() => _jsonResponse({ detail: 'invalid filter' }, 422));
    try {
      await apiFetch('/dashboard/alerts');
      throw new Error('should have thrown');
    } catch (err) {
      expect(err).toBeInstanceOf(ApiError);
      expect((err as ApiError).status).toBe(422);
      expect((err as ApiError).message).toBe('invalid filter');
    }
  });

  it('parses successful JSON response', async () => {
    _setAuth('jwt-abc');
    _mockFetch(() => _jsonResponse({ value: 42 }));
    const data = await apiFetch<{ value: number }>('/dashboard/stats');
    expect(data).toEqual({ value: 42 });
  });
});

describe('endpoint helpers', () => {
  it('login does not require a stored token and posts username+password', async () => {
    let body: string | undefined;
    let url: string | undefined;
    _mockFetch((input, init) => {
      url = String(input);
      body = init?.body as string;
      return _jsonResponse({ token: 'NEW', expires_in: 3600 });
    });
    const r = await login('admin', 'pw');
    expect(url).toBe('/auth/login');
    expect(JSON.parse(body ?? '{}')).toEqual({ username: 'admin', password: 'pw' });
    expect(r.token).toBe('NEW');
  });

  it('listAlerts builds query string', async () => {
    _setAuth('t');
    let url: string | undefined;
    _mockFetch((input) => {
      url = String(input);
      return _jsonResponse({ items: [], total: 0, page: 1, limit: 20 });
    });
    await listAlerts({ page: 2, limit: 50, severity: 'HIGH' });
    expect(url).toContain('page=2');
    expect(url).toContain('limit=50');
    expect(url).toContain('severity=HIGH');
  });

  it('listAlerts with no filters posts to bare /dashboard/alerts', async () => {
    _setAuth('t');
    let url: string | undefined;
    _mockFetch((input) => {
      url = String(input);
      return _jsonResponse({ items: [], total: 0, page: 1, limit: 20 });
    });
    await listAlerts();
    expect(url).toBe('/dashboard/alerts');
  });

  it('getAlert encodes the id into the path', async () => {
    _setAuth('t');
    let url: string | undefined;
    _mockFetch((input) => {
      url = String(input);
      return _jsonResponse({ id: 'abc' });
    });
    await getAlert('a/b');
    expect(url).toBe('/dashboard/alerts/a%2Fb');
  });

  it('submitFeedback POSTs the label', async () => {
    _setAuth('t');
    let method: string | undefined;
    let body: string | undefined;
    _mockFetch((_input, init) => {
      method = init?.method;
      body = init?.body as string;
      return _jsonResponse({ id: 'x', label: 'real' });
    });
    await submitFeedback('x', 'real');
    expect(method).toBe('POST');
    expect(JSON.parse(body ?? '{}')).toEqual({ label: 'real' });
  });

  it('getStats returns the stats envelope', async () => {
    _setAuth('t');
    _mockFetch(() =>
      _jsonResponse({
        today_total: 1,
        today_real: 0,
        today_false: 0,
        false_alarm_rate: 0,
        model_version: 'v',
        last_retrain_ts: null,
      }),
    );
    const stats = await getStats();
    expect(stats.today_total).toBe(1);
  });

  it('listVersions returns the array', async () => {
    _setAuth('t');
    _mockFetch(() =>
      _jsonResponse([
        {
          name: 'a.pt',
          path: '/m/a.pt',
          size_bytes: 100,
          mtime: '2026-01-01T00:00:00+00:00',
          is_current: true,
        },
      ]),
    );
    const versions = await listVersions();
    expect(versions).toHaveLength(1);
    expect(versions[0]?.name).toBe('a.pt');
  });

  it('rollbackModel posts version + confirm:true', async () => {
    _setAuth('t');
    let body: string | undefined;
    _mockFetch((_input, init) => {
      body = init?.body as string;
      return _jsonResponse({ version: 'v.pt' });
    });
    await rollbackModel('v.pt');
    expect(JSON.parse(body ?? '{}')).toEqual({ version: 'v.pt', confirm: true });
  });
});

describe('streamScores', () => {
  it('parses data events and heartbeats', async () => {
    _setAuth('t');
    const encoder = new TextEncoder();
    const events = [
      `data: ${JSON.stringify({
        ts: '2026-05-19T10:00:00+00:00',
        log_score: 0.42,
        funnel_score: 0.11,
        log_threshold: 0.85,
        funnel_threshold: 0.85,
      })}\n\n`,
      ': heartbeat\n\n',
      `data: ${JSON.stringify({
        ts: '2026-05-19T10:00:01+00:00',
        log_score: null,
        funnel_score: null,
        log_threshold: 0.85,
        funnel_threshold: 0.85,
      })}\n\n`,
    ];
    let i = 0;
    const stream = new ReadableStream<Uint8Array>({
      pull(controller) {
        if (i < events.length) {
          controller.enqueue(encoder.encode(events[i] ?? ''));
          i += 1;
        } else {
          controller.close();
        }
      },
    });
    const fetchImpl = vi.fn(
      () =>
        new Response(stream, {
          status: 200,
          headers: { 'Content-Type': 'text/event-stream' },
        }),
    );

    const seenData: number[] = [];
    let heartbeatCount = 0;
    let errorCount = 0;
    const done = new Promise<void>((resolve) => {
      streamScores(
        {
          onData: (e) => {
            seenData.push(e.log_score ?? -1);
            if (seenData.length === 2) {
              resolve();
            }
          },
          onHeartbeat: () => {
            heartbeatCount += 1;
          },
          onError: () => {
            errorCount += 1;
          },
        },
        { fetchImpl: fetchImpl as unknown as typeof fetch },
      );
    });
    await done;
    expect(seenData).toEqual([0.42, -1]);
    expect(heartbeatCount).toBe(1);
    expect(errorCount).toBe(0);
  });

  it('401 logs out and calls onError', async () => {
    _setAuth('t');
    const fetchImpl = vi.fn(() => _jsonResponse({ detail: 'no' }, 401));
    let error: Error | undefined;
    streamScores(
      {
        onData: () => {
          /* noop */
        },
        onError: (e) => {
          error = e;
        },
      },
      { fetchImpl: fetchImpl as unknown as typeof fetch },
    );
    await new Promise((r) => setTimeout(r, 5));
    expect(useAuthStore.getState().token).toBeNull();
    expect(error).toBeInstanceOf(ApiError);
  });

  it('no token in store → onError without fetch', async () => {
    const fetchImpl = vi.fn();
    let error: Error | undefined;
    streamScores(
      {
        onData: () => undefined,
        onError: (e) => {
          error = e;
        },
      },
      { fetchImpl: fetchImpl as unknown as typeof fetch },
    );
    await new Promise((r) => setTimeout(r, 5));
    expect(fetchImpl).not.toHaveBeenCalled();
    expect(error).toBeInstanceOf(ApiError);
  });

  it('abort handle cancels the in-flight stream', async () => {
    _setAuth('t');
    const fetchImpl = vi.fn(
      (_input: RequestInfo | URL, init?: RequestInit) =>
        new Promise<Response>((_resolve, reject) => {
          init?.signal?.addEventListener('abort', () => {
            const err = new Error('aborted');
            err.name = 'AbortError';
            reject(err);
          });
        }),
    );
    let errorCount = 0;
    const cancel = streamScores(
      {
        onData: () => undefined,
        onError: () => {
          errorCount += 1;
        },
      },
      { fetchImpl: fetchImpl as unknown as typeof fetch },
    );
    cancel();
    await new Promise((r) => setTimeout(r, 10));
    expect(errorCount).toBe(0);
  });
});
