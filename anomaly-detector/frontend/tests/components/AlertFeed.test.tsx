import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { MemoryRouter } from 'react-router-dom';
import { AlertFeed } from '@/components/AlertFeed';
import type { Alert, AlertListResponse } from '@/api/types';
import { ApiError } from '@/api/types';

const listAlertsMock = vi.fn<(filters?: object) => Promise<AlertListResponse>>();
const submitFeedbackMock = vi.fn<(id: string, label: string) => Promise<Alert>>();

vi.mock('@/api/client', () => ({
  listAlerts: (f?: object) => listAlertsMock(f),
  submitFeedback: (id: string, label: string) => submitFeedbackMock(id, label),
}));

beforeEach(() => {
  listAlertsMock.mockReset();
  submitFeedbackMock.mockReset();
});

afterEach(() => {
  vi.useRealTimers();
});

const ALERT_A: Alert = {
  id: '11111111-1111-1111-1111-111111111111',
  timestamp: '2026-05-19T10:00:00+00:00',
  type: 'log',
  service: 'svc-a',
  score: 0.95,
  severity: 'HIGH',
  description: 'A',
  affected_users: 1,
  sample_logs: [],
  funnel_breakdown: null,
  label: null,
  auto_label: null,
  created_at: '2026-05-19T10:00:00+00:00',
  model_version: 'v',
  request_ids: [],
  correlated_into: null,
};

function _renderFeed(initialPath = '/dashboard'): void {
  render(
    <MemoryRouter initialEntries={[initialPath]}>
      <AlertFeed />
    </MemoryRouter>,
  );
}

describe('AlertFeed', () => {
  it('shows loading skeletons before the first fetch resolves', () => {
    listAlertsMock.mockReturnValue(new Promise(() => undefined));
    _renderFeed();
    expect(screen.getByTestId('alert-feed-loading')).toBeInTheDocument();
  });

  it('renders the empty state when total is zero', async () => {
    listAlertsMock.mockResolvedValue({ items: [], total: 0, page: 1, limit: 20 });
    _renderFeed();
    expect(await screen.findByTestId('alert-feed-empty')).toBeInTheDocument();
  });

  it('renders the list and pagination on success', async () => {
    listAlertsMock.mockResolvedValue({
      items: [ALERT_A],
      total: 1,
      page: 1,
      limit: 20,
    });
    _renderFeed();
    expect(await screen.findByTestId('alert-feed')).toBeInTheDocument();
    expect(screen.getByTestId(`alert-${ALERT_A.id}`)).toBeInTheDocument();
    expect(screen.getByTestId('alert-feed-pagination')).toBeInTheDocument();
  });

  it('renders the error state on ApiError', async () => {
    listAlertsMock.mockRejectedValue(new ApiError('redis down', 503));
    _renderFeed();
    expect(await screen.findByTestId('alert-feed-error')).toHaveTextContent('redis down');
  });

  it('initial filters are read from URL search params', async () => {
    listAlertsMock.mockResolvedValue({ items: [], total: 0, page: 2, limit: 20 });
    _renderFeed('/dashboard?severity=HIGH&page=2');
    await waitFor(() => {
      expect(listAlertsMock).toHaveBeenCalled();
    });
    const firstCall = listAlertsMock.mock.calls[0]?.[0];
    expect(firstCall).toMatchObject({ severity: 'HIGH', page: 2, limit: 20 });
  });

  it('changing a filter triggers a new fetch (debounced)', async () => {
    listAlertsMock.mockResolvedValue({ items: [], total: 0, page: 1, limit: 20 });
    _renderFeed();
    await screen.findByTestId('alert-feed-empty');
    const select = await screen.findByLabelText(/severity/i);
    const user = userEvent.setup();
    await user.selectOptions(select, 'HIGH');
    // The debounce is 300ms; wait for the next fetch to fire.
    await waitFor(
      () => {
        const last = listAlertsMock.mock.calls.at(-1)?.[0] as { severity?: string };
        expect(last?.severity).toBe('HIGH');
      },
      { timeout: 2000 },
    );
  });

  it('optimistic feedback updates the visible label before the API resolves', async () => {
    listAlertsMock.mockResolvedValue({
      items: [{ ...ALERT_A, label: null }],
      total: 1,
      page: 1,
      limit: 20,
    });
    let resolveFeedback: ((value: Alert) => void) | undefined;
    submitFeedbackMock.mockReturnValue(
      new Promise<Alert>((resolve) => {
        resolveFeedback = resolve;
      }),
    );
    _renderFeed();
    await screen.findByTestId('alert-feed');
    const user = userEvent.setup();
    await user.click(screen.getByTestId(`alert-${ALERT_A.id}-real`));
    // While the API is in-flight, the button reflects the optimistic label
    // (aria-pressed=true) and the entire group is disabled.
    expect(screen.getByTestId(`alert-${ALERT_A.id}-real`)).toHaveAttribute('aria-pressed', 'true');
    expect(screen.getByTestId(`alert-${ALERT_A.id}-real`)).toBeDisabled();
    resolveFeedback?.({ ...ALERT_A, label: 'real' });
    await waitFor(() => {
      expect(screen.getByTestId(`alert-${ALERT_A.id}-real`)).not.toBeDisabled();
    });
  });

  it('reverts optimistic update when feedback fails', async () => {
    listAlertsMock.mockResolvedValue({
      items: [{ ...ALERT_A, label: null }],
      total: 1,
      page: 1,
      limit: 20,
    });
    submitFeedbackMock.mockRejectedValue(new ApiError('boom', 500));
    _renderFeed();
    await screen.findByTestId('alert-feed');
    const user = userEvent.setup();
    await user.click(screen.getByTestId(`alert-${ALERT_A.id}-real`));
    await waitFor(() => {
      expect(screen.getByTestId(`alert-${ALERT_A.id}-real`)).not.toBeDisabled();
    });
    // Reverted to original label (null) — aria-pressed false again.
    expect(screen.getByTestId(`alert-${ALERT_A.id}-real`)).toHaveAttribute(
      'aria-pressed',
      'false',
    );
  });

  it('prev button is disabled on page 1 and next disabled when total ≤ page*limit', async () => {
    listAlertsMock.mockResolvedValue({
      items: [ALERT_A],
      total: 1,
      page: 1,
      limit: 20,
    });
    _renderFeed();
    await screen.findByTestId('alert-feed');
    const prev = screen.getByRole('button', { name: /prev/i });
    const next = screen.getByRole('button', { name: /next/i });
    expect(prev).toBeDisabled();
    expect(next).toBeDisabled();
  });
});
