import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { MemoryRouter, Route, Routes } from 'react-router-dom';
import { AlertDetail } from '@/pages/AlertDetail';
import { ApiError, type Alert } from '@/api/types';

const getAlertMock = vi.fn<(id: string) => Promise<Alert>>();
const submitFeedbackMock = vi.fn<(id: string, label: string) => Promise<Alert>>();

vi.mock('@/api/client', () => ({
  getAlert: (id: string) => getAlertMock(id),
  submitFeedback: (id: string, label: string) => submitFeedbackMock(id, label),
}));

beforeEach(() => {
  getAlertMock.mockReset();
  submitFeedbackMock.mockReset();
});

afterEach(() => {
  vi.useRealTimers();
});

const ALERT: Alert = {
  id: '11111111-1111-1111-1111-111111111111',
  timestamp: '2026-05-19T10:00:00+00:00',
  type: 'log',
  service: 'svc',
  score: 0.95,
  severity: 'HIGH',
  description: 'rate spike',
  affected_users: 1,
  sample_logs: ['log'],
  funnel_breakdown: null,
  label: null,
  auto_label: null,
  created_at: '2026-05-19T10:00:00+00:00',
  model_version: 'v',
  request_ids: [],
  correlated_into: null,
};

function _renderAt(path: string): void {
  render(
    <MemoryRouter initialEntries={[path]}>
      <Routes>
        <Route path="/dashboard/alerts/:alertId" element={<AlertDetail />} />
        <Route path="/dashboard" element={<div>dashboard</div>} />
      </Routes>
    </MemoryRouter>,
  );
}

describe('AlertDetail page', () => {
  it('shows loading state on mount', () => {
    getAlertMock.mockReturnValue(new Promise(() => undefined));
    _renderAt(`/dashboard/alerts/${ALERT.id}`);
    expect(screen.getByTestId('alert-detail-loading')).toBeInTheDocument();
  });

  it('renders the AlertCard on success', async () => {
    getAlertMock.mockResolvedValue(ALERT);
    _renderAt(`/dashboard/alerts/${ALERT.id}`);
    expect(await screen.findByTestId(`alert-${ALERT.id}`)).toBeInTheDocument();
  });

  it('shows error message on ApiError', async () => {
    getAlertMock.mockRejectedValue(new ApiError('not found', 404));
    _renderAt(`/dashboard/alerts/${ALERT.id}`);
    expect(await screen.findByTestId('alert-detail-error')).toHaveTextContent('not found');
  });

  it('back link points at /dashboard', () => {
    getAlertMock.mockReturnValue(new Promise(() => undefined));
    _renderAt(`/dashboard/alerts/${ALERT.id}`);
    const link = screen.getByRole('link', { name: /back to dashboard/i });
    expect(link).toHaveAttribute('href', '/dashboard');
  });

  it('optimistic feedback reconciles with server response', async () => {
    getAlertMock.mockResolvedValue(ALERT);
    submitFeedbackMock.mockResolvedValue({ ...ALERT, label: 'real' });
    _renderAt(`/dashboard/alerts/${ALERT.id}`);
    await screen.findByTestId(`alert-${ALERT.id}`);
    const user = userEvent.setup();
    await user.click(screen.getByTestId(`alert-${ALERT.id}-real`));
    await waitFor(() => {
      expect(screen.getByTestId(`alert-${ALERT.id}-real`)).toHaveAttribute(
        'aria-pressed',
        'true',
      );
      expect(screen.getByTestId(`alert-${ALERT.id}-real`)).not.toBeDisabled();
    });
  });

  it('reverts on feedback failure', async () => {
    getAlertMock.mockResolvedValue(ALERT);
    submitFeedbackMock.mockRejectedValue(new ApiError('boom', 500));
    _renderAt(`/dashboard/alerts/${ALERT.id}`);
    await screen.findByTestId(`alert-${ALERT.id}`);
    const user = userEvent.setup();
    await user.click(screen.getByTestId(`alert-${ALERT.id}-false`));
    await waitFor(() => {
      expect(screen.getByTestId(`alert-${ALERT.id}-false`)).not.toBeDisabled();
    });
    expect(screen.getByTestId(`alert-${ALERT.id}-false`)).toHaveAttribute(
      'aria-pressed',
      'false',
    );
  });
});
