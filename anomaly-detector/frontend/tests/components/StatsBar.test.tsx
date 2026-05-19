import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { render, screen, waitFor } from '@testing-library/react';
import { StatsBar } from '@/components/StatsBar';
import { ApiError, type StatsResponse } from '@/api/types';

const getStatsMock = vi.fn<() => Promise<StatsResponse>>();

vi.mock('@/api/client', () => ({
  getStats: () => getStatsMock(),
}));

beforeEach(() => {
  getStatsMock.mockReset();
});

afterEach(() => {
  vi.useRealTimers();
});

const SAMPLE: StatsResponse = {
  today_total: 12,
  today_real: 4,
  today_false: 2,
  false_alarm_rate: 0.3333,
  model_version: 'model_20260519.pt',
  last_retrain_ts: '2026-05-19T02:00:00+00:00',
};

describe('StatsBar', () => {
  it('renders loading skeletons on first mount', () => {
    getStatsMock.mockReturnValue(new Promise(() => undefined));
    render(<StatsBar />);
    expect(screen.getByTestId('stats-bar')).toHaveAttribute('data-status', 'loading');
  });

  it('renders the stats once the fetch resolves', async () => {
    getStatsMock.mockResolvedValue(SAMPLE);
    render(<StatsBar />);
    await waitFor(() => {
      expect(screen.getByTestId('stats-bar')).toHaveAttribute('data-status', 'success');
    });
    expect(screen.getByText('12')).toBeInTheDocument();
    expect(screen.getByText('4')).toBeInTheDocument();
    expect(screen.getByText('2')).toBeInTheDocument();
    expect(screen.getByText(/33\.3%/)).toBeInTheDocument();
    expect(screen.getByText('model_20260519.pt')).toBeInTheDocument();
  });

  it('renders error state when getStats rejects with ApiError', async () => {
    getStatsMock.mockRejectedValue(new ApiError('redis unavailable', 503));
    render(<StatsBar />);
    await waitFor(() => {
      expect(screen.getByTestId('stats-bar')).toHaveAttribute('data-status', 'error');
    });
    expect(screen.getByRole('alert')).toHaveTextContent(/redis unavailable/);
  });

  it('falls back to a generic message on non-ApiError exceptions', async () => {
    getStatsMock.mockRejectedValue(new TypeError('Network failed'));
    render(<StatsBar />);
    await waitFor(() => {
      expect(screen.getByTestId('stats-bar')).toHaveAttribute('data-status', 'error');
    });
    expect(screen.getByRole('alert')).toHaveTextContent(/stats unavailable/i);
  });

  it('shows the dash placeholder when last_retrain_ts is null', async () => {
    getStatsMock.mockResolvedValue({ ...SAMPLE, last_retrain_ts: null });
    render(<StatsBar />);
    await waitFor(() => {
      expect(screen.getByText(/retrained —/)).toBeInTheDocument();
    });
  });

  it('renders the flat trend arrow on first render', async () => {
    getStatsMock.mockResolvedValue(SAMPLE);
    render(<StatsBar />);
    await waitFor(() => {
      expect(screen.getByTestId('stats-bar')).toHaveAttribute('data-status', 'success');
    });
    expect(screen.getByText('→')).toBeInTheDocument();
  });

  it('schedules a 30s refresh interval', async () => {
    const setSpy = vi.spyOn(globalThis, 'setInterval');
    getStatsMock.mockResolvedValue(SAMPLE);
    render(<StatsBar />);
    await waitFor(() => {
      expect(screen.getByTestId('stats-bar')).toHaveAttribute('data-status', 'success');
    });
    expect(setSpy).toHaveBeenCalledWith(expect.any(Function), 30_000);
  });

  it('clears the interval on unmount', async () => {
    getStatsMock.mockResolvedValue(SAMPLE);
    const clearSpy = vi.spyOn(globalThis, 'clearInterval');
    const { unmount } = render(<StatsBar />);
    await waitFor(() => {
      expect(screen.getByTestId('stats-bar')).toHaveAttribute('data-status', 'success');
    });
    unmount();
    expect(clearSpy).toHaveBeenCalled();
  });
});
