import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { render, screen, waitFor } from '@testing-library/react';
import type { AlertListResponse, ModelVersionInfo, StatsResponse } from '@/api/types';
import { useAuthStore } from '@/store/auth';

const FUTURE = Math.floor(Date.now() / 1000) + 3600;

const listAlertsMock = vi.fn<() => Promise<AlertListResponse>>();
const getStatsMock = vi.fn<() => Promise<StatsResponse>>();
const listVersionsMock = vi.fn<() => Promise<ModelVersionInfo[]>>();
const streamScoresMock = vi.fn<() => () => void>();

vi.mock('@/api/client', () => ({
  listAlerts: () => listAlertsMock(),
  getStats: () => getStatsMock(),
  listVersions: () => listVersionsMock(),
  streamScores: () => streamScoresMock(),
}));

const originalPushState = window.history.pushState.bind(window.history);

beforeEach(() => {
  useAuthStore.setState({ token: null, username: null, expiresAt: null });
  listAlertsMock.mockResolvedValue({ items: [], total: 0, page: 1, limit: 20 });
  getStatsMock.mockResolvedValue({
    today_total: 0,
    today_real: 0,
    today_false: 0,
    false_alarm_rate: 0,
    model_version: 'fallback',
    last_retrain_ts: null,
  });
  listVersionsMock.mockResolvedValue([]);
  streamScoresMock.mockReturnValue(() => undefined);
});

afterEach(() => {
  useAuthStore.setState({ token: null, username: null, expiresAt: null });
  // Reset URL.
  originalPushState({}, '', '/');
});

async function _bootApp(initialPath: string): Promise<void> {
  originalPushState({}, '', initialPath);
  const { App } = await import('@/App');
  render(<App />);
}

describe('App routing', () => {
  it('unauthenticated request to /dashboard redirects to /dashboard/login', async () => {
    await _bootApp('/dashboard');
    expect(await screen.findByRole('button', { name: /sign in/i })).toBeInTheDocument();
  });

  it('authenticated /dashboard renders the dashboard page', async () => {
    useAuthStore.setState({ token: 'jwt', username: 'admin', expiresAt: FUTURE });
    await _bootApp('/dashboard');
    await waitFor(() => {
      expect(screen.getByTestId('sidebar')).toBeInTheDocument();
    });
    // StatsBar fetches and renders inside the layout.
    expect(screen.getByTestId('stats-bar')).toBeInTheDocument();
  });

  it('unknown path falls back to /dashboard', async () => {
    useAuthStore.setState({ token: 'jwt', username: 'admin', expiresAt: FUTURE });
    await _bootApp('/something-else');
    await waitFor(() => {
      expect(screen.getByTestId('sidebar')).toBeInTheDocument();
    });
  });

  it('authenticated /dashboard/model renders ModelInfo', async () => {
    useAuthStore.setState({ token: 'jwt', username: 'admin', expiresAt: FUTURE });
    await _bootApp('/dashboard/model');
    await waitFor(() => {
      expect(screen.getByText(/no model versions yet/i)).toBeInTheDocument();
    });
  });
});
