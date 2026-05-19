import { describe, expect, it, vi } from 'vitest';
import { render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { AlertCard } from '@/components/AlertCard';
import type { Alert } from '@/api/types';

const BASE: Alert = {
  id: '11111111-1111-1111-1111-111111111111',
  timestamp: '2026-05-19T10:00:00+00:00',
  type: 'log',
  service: 'payment-service',
  score: 0.95,
  severity: 'HIGH',
  description: 'rate spike',
  affected_users: 42,
  sample_logs: [
    '2026-05-19T10:00:01 ERROR gateway timeout 1ms',
    '2026-05-19T10:00:02 ERROR gateway timeout 2ms',
  ],
  funnel_breakdown: null,
  label: null,
  auto_label: null,
  created_at: '2026-05-19T10:00:00+00:00',
  model_version: 'fallback',
  request_ids: [],
  correlated_into: null,
};

describe('AlertCard', () => {
  it('renders severity badge, service, description', () => {
    render(<AlertCard alert={BASE} />);
    expect(screen.getByText('HIGH')).toBeInTheDocument();
    expect(screen.getByText('payment-service')).toBeInTheDocument();
    expect(screen.getByText('rate spike')).toBeInTheDocument();
  });

  it('tags the card with severity + type for styling', () => {
    render(<AlertCard alert={BASE} />);
    const card = screen.getByTestId(`alert-${BASE.id}`);
    expect(card).toHaveAttribute('data-severity', 'HIGH');
    expect(card).toHaveAttribute('data-type', 'log');
  });

  it('shows sample logs inside a <pre> with overflow', () => {
    render(<AlertCard alert={BASE} />);
    const pre = screen.getByTestId(`alert-${BASE.id}-logs`);
    expect(pre.tagName).toBe('PRE');
    expect(pre).toHaveTextContent('gateway timeout 1ms');
    expect(pre).toHaveTextContent('gateway timeout 2ms');
  });

  it('renders FunnelBreakdown only for type=funnel with non-null breakdown', () => {
    const log = { ...BASE };
    const funnel: Alert = {
      ...BASE,
      id: '22222222-2222-2222-2222-222222222222',
      type: 'funnel',
      funnel_breakdown: { page_view: 1.5, purchase: -2.0 },
    };
    const { rerender } = render(<AlertCard alert={log} />);
    expect(screen.queryByTestId('funnel-breakdown')).not.toBeInTheDocument();
    rerender(<AlertCard alert={funnel} />);
    expect(screen.getByTestId('funnel-breakdown')).toBeInTheDocument();
  });

  it('omits feedback buttons when no onFeedback prop is provided', () => {
    render(<AlertCard alert={BASE} />);
    expect(screen.queryByRole('group', { name: /mark alert/i })).not.toBeInTheDocument();
  });

  it('clicking a feedback button calls the handler with the right label', async () => {
    const handler = vi.fn();
    render(<AlertCard alert={BASE} onFeedback={handler} />);
    const user = userEvent.setup();
    await user.click(screen.getByTestId(`alert-${BASE.id}-real`));
    expect(handler).toHaveBeenCalledWith('real');
    await user.click(screen.getByTestId(`alert-${BASE.id}-false`));
    expect(handler).toHaveBeenCalledWith('false');
  });

  it('disables all feedback buttons while pendingLabel is set', () => {
    render(<AlertCard alert={BASE} onFeedback={() => undefined} pendingLabel="real" />);
    expect(screen.getByTestId(`alert-${BASE.id}-real`)).toBeDisabled();
    expect(screen.getByTestId(`alert-${BASE.id}-false`)).toBeDisabled();
    expect(screen.getByTestId(`alert-${BASE.id}-ignore`)).toBeDisabled();
  });

  it('marks the current label as pressed (aria-pressed=true)', () => {
    render(
      <AlertCard
        alert={{ ...BASE, label: 'real' }}
        onFeedback={() => undefined}
      />,
    );
    expect(screen.getByTestId(`alert-${BASE.id}-real`)).toHaveAttribute('aria-pressed', 'true');
    expect(screen.getByTestId(`alert-${BASE.id}-false`)).toHaveAttribute('aria-pressed', 'false');
  });

  it('hides sample-logs section when there are no sample logs', () => {
    render(<AlertCard alert={{ ...BASE, sample_logs: [] }} />);
    expect(screen.queryByTestId(`alert-${BASE.id}-logs`)).not.toBeInTheDocument();
  });
});
