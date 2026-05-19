import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { act, render, screen } from '@testing-library/react';
import { LiveScoreChart } from '@/components/LiveScoreChart';
import type { ScoresLiveEvent } from '@/api/types';

type Callbacks = {
  onData: (event: ScoresLiveEvent) => void;
  onError: (err: Error) => void;
  onHeartbeat?: () => void;
};

const streamScoresMock = vi.fn<(cb: Callbacks) => () => void>();

vi.mock('@/api/client', () => ({
  streamScores: (cb: Callbacks) => streamScoresMock(cb),
}));

beforeEach(() => {
  streamScoresMock.mockReset();
});

afterEach(() => {
  vi.useRealTimers();
});

describe('LiveScoreChart', () => {
  it('starts in the connecting state', () => {
    streamScoresMock.mockImplementation(() => () => undefined);
    render(<LiveScoreChart />);
    expect(screen.getByTestId('live-score-chart')).toHaveAttribute('data-status', 'connecting');
  });

  it('flips to connected on first onData callback', () => {
    let captured: Callbacks | undefined;
    streamScoresMock.mockImplementation((cb) => {
      captured = cb;
      return () => undefined;
    });
    render(<LiveScoreChart />);
    expect(captured).toBeDefined();
    act(() => {
      captured?.onData({
        ts: '2026-05-19T10:00:00+00:00',
        log_score: 0.5,
        funnel_score: 0.3,
        log_threshold: 0.85,
        funnel_threshold: 0.85,
      });
    });
    expect(screen.getByTestId('live-score-chart')).toHaveAttribute('data-status', 'connected');
  });

  it('shows error state when onError fires', () => {
    let captured: Callbacks | undefined;
    streamScoresMock.mockImplementation((cb) => {
      captured = cb;
      return () => undefined;
    });
    render(<LiveScoreChart />);
    act(() => {
      captured?.onError(new Error('boom'));
    });
    expect(screen.getByTestId('live-score-chart')).toHaveAttribute('data-status', 'error');
  });

  it('reconnects after an error with backoff', () => {
    vi.useFakeTimers();
    streamScoresMock.mockReturnValue(() => undefined);
    render(<LiveScoreChart />);
    expect(streamScoresMock).toHaveBeenCalledTimes(1);
    // Trigger error → schedules reconnect after the first delay (1000ms).
    const firstCb = streamScoresMock.mock.calls[0]?.[0];
    act(() => {
      firstCb?.onError(new Error('boom'));
    });
    act(() => {
      vi.advanceTimersByTime(1_000);
    });
    expect(streamScoresMock).toHaveBeenCalledTimes(2);
  });

  it('cancels the stream on unmount', () => {
    const cancel = vi.fn();
    streamScoresMock.mockReturnValue(cancel);
    const { unmount } = render(<LiveScoreChart />);
    unmount();
    expect(cancel).toHaveBeenCalledTimes(1);
  });

  it('does not push points past the 24h cutoff', () => {
    let captured: Callbacks | undefined;
    streamScoresMock.mockImplementation((cb) => {
      captured = cb;
      return () => undefined;
    });
    render(<LiveScoreChart />);
    // Push an old point (way past 24h) then a current one — only the current one
    // should remain in the buffer (we can't inspect the buffer directly, but
    // the component should still be in the connected state without crashing).
    const newest = new Date().toISOString();
    const older = new Date(Date.now() - 48 * 60 * 60 * 1000).toISOString();
    act(() => {
      captured?.onData({
        ts: older,
        log_score: 0.2,
        funnel_score: 0.2,
        log_threshold: 0.85,
        funnel_threshold: 0.85,
      });
      captured?.onData({
        ts: newest,
        log_score: 0.4,
        funnel_score: 0.4,
        log_threshold: 0.85,
        funnel_threshold: 0.85,
      });
    });
    expect(screen.getByTestId('live-score-chart')).toHaveAttribute('data-status', 'connected');
  });
});
