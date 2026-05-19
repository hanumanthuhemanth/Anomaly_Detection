import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { MemoryRouter } from 'react-router-dom';
import { ModelInfo } from '@/pages/ModelInfo';
import { ApiError, type ModelVersionInfo, type RollbackResponse } from '@/api/types';

const listVersionsMock = vi.fn<() => Promise<ModelVersionInfo[]>>();
const rollbackModelMock = vi.fn<(version: string) => Promise<RollbackResponse>>();

vi.mock('@/api/client', () => ({
  listVersions: () => listVersionsMock(),
  rollbackModel: (v: string) => rollbackModelMock(v),
}));

beforeEach(() => {
  listVersionsMock.mockReset();
  rollbackModelMock.mockReset();
});

afterEach(() => {
  vi.useRealTimers();
});

const V1: ModelVersionInfo = {
  name: 'model_20260518.pt',
  path: '/m/model_20260518.pt',
  size_bytes: 1_500_000,
  mtime: '2026-05-18T02:00:00+00:00',
  is_current: false,
};
const V2: ModelVersionInfo = {
  name: 'model_20260519.pt',
  path: '/m/model_20260519.pt',
  size_bytes: 1_510_000,
  mtime: '2026-05-19T02:00:00+00:00',
  is_current: true,
};

function _render(): void {
  render(
    <MemoryRouter>
      <ModelInfo />
    </MemoryRouter>,
  );
}

describe('ModelInfo page', () => {
  it('shows loading state on mount', () => {
    listVersionsMock.mockReturnValue(new Promise(() => undefined));
    _render();
    expect(screen.getByTestId('model-info-loading')).toBeInTheDocument();
  });

  it('renders one row per version with current flag', async () => {
    listVersionsMock.mockResolvedValue([V2, V1]);
    _render();
    await waitFor(() => {
      expect(screen.getByTestId('model-versions-table')).toBeInTheDocument();
    });
    expect(screen.getByTestId(`model-row-${V1.name}`)).toBeInTheDocument();
    expect(screen.getByTestId(`model-row-${V2.name}`)).toBeInTheDocument();
    expect(screen.getAllByText('current')).toHaveLength(1);
  });

  it('renders an empty state when no versions exist', async () => {
    listVersionsMock.mockResolvedValue([]);
    _render();
    expect(await screen.findByText(/no model versions yet/i)).toBeInTheDocument();
  });

  it('renders the error state on ApiError', async () => {
    listVersionsMock.mockRejectedValue(new ApiError('boom', 500));
    _render();
    expect(await screen.findByTestId('model-info-error')).toHaveTextContent('boom');
  });

  it('rollback button is disabled on the current version', async () => {
    listVersionsMock.mockResolvedValue([V2, V1]);
    _render();
    await screen.findByTestId('model-versions-table');
    expect(screen.getByTestId(`rollback-${V2.name}`)).toBeDisabled();
    expect(screen.getByTestId(`rollback-${V1.name}`)).not.toBeDisabled();
  });

  it('clicking rollback opens the confirm modal', async () => {
    listVersionsMock.mockResolvedValue([V2, V1]);
    _render();
    await screen.findByTestId('model-versions-table');
    const user = userEvent.setup();
    await user.click(screen.getByTestId(`rollback-${V1.name}`));
    expect(screen.getByTestId('rollback-modal')).toBeInTheDocument();
    expect(screen.getByText(/roll back to model_20260518/i)).toBeInTheDocument();
  });

  it('confirming the modal calls rollbackModel + refreshes the list', async () => {
    listVersionsMock
      .mockResolvedValueOnce([V2, V1])
      .mockResolvedValueOnce([
        { ...V1, is_current: true },
        { ...V2, is_current: false },
      ]);
    rollbackModelMock.mockResolvedValue({ version: V1.name });
    _render();
    await screen.findByTestId('model-versions-table');
    const user = userEvent.setup();
    await user.click(screen.getByTestId(`rollback-${V1.name}`));
    await user.click(screen.getByTestId('rollback-confirm'));
    await waitFor(() => {
      expect(rollbackModelMock).toHaveBeenCalledWith(V1.name);
    });
    await waitFor(() => {
      expect(screen.queryByTestId('rollback-modal')).not.toBeInTheDocument();
    });
    // After refresh, V1 is now current.
    expect(screen.getByTestId(`rollback-${V1.name}`)).toBeDisabled();
  });

  it('rollback failure surfaces in the modal and keeps it open', async () => {
    listVersionsMock.mockResolvedValue([V2, V1]);
    rollbackModelMock.mockRejectedValue(new ApiError('hot-swap failed', 500));
    _render();
    await screen.findByTestId('model-versions-table');
    const user = userEvent.setup();
    await user.click(screen.getByTestId(`rollback-${V1.name}`));
    await user.click(screen.getByTestId('rollback-confirm'));
    expect(await screen.findByRole('alert')).toHaveTextContent(/hot-swap failed/i);
    // Modal stays open after error.
    expect(screen.getByTestId('rollback-modal')).toBeInTheDocument();
  });

  it('cancel button closes the modal', async () => {
    listVersionsMock.mockResolvedValue([V2, V1]);
    _render();
    await screen.findByTestId('model-versions-table');
    const user = userEvent.setup();
    await user.click(screen.getByTestId(`rollback-${V1.name}`));
    await user.click(screen.getByRole('button', { name: /cancel/i }));
    expect(screen.queryByTestId('rollback-modal')).not.toBeInTheDocument();
  });
});
