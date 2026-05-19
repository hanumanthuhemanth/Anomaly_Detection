import { afterEach, beforeEach, describe, expect, it } from 'vitest';
import { act, render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { MemoryRouter, Route, Routes } from 'react-router-dom';
import { Layout } from '@/components/Layout';
import { useAuthStore } from '@/store/auth';

const FUTURE = Math.floor(Date.now() / 1000) + 3600;

// Wrap zustand setState() in act() so React batches the re-render of any
// component already subscribed to the store (e.g. Layout from the previous
// test still mid-cleanup). Without this we see the "not wrapped in act(...)"
// warning that test-library emits when an external store push triggers a
// hook re-render outside the test's render() boundary.
beforeEach(() => {
  act(() => {
    useAuthStore.setState({ token: 'jwt', username: 'admin', expiresAt: FUTURE });
  });
});

afterEach(() => {
  act(() => {
    useAuthStore.setState({ token: null, username: null, expiresAt: null });
  });
});

function _render(): void {
  render(
    <MemoryRouter initialEntries={['/dashboard']}>
      <Routes>
        <Route element={<Layout />}>
          <Route path="/dashboard" element={<div>home</div>} />
          <Route path="/dashboard/model" element={<div>model</div>} />
        </Route>
        <Route path="/dashboard/login" element={<div>login-page</div>} />
      </Routes>
    </MemoryRouter>,
  );
}

describe('Layout', () => {
  it('renders the sidebar with nav links and the outlet', () => {
    _render();
    const sidebar = screen.getByTestId('sidebar');
    expect(sidebar).toBeInTheDocument();
    expect(screen.getByRole('link', { name: 'Dashboard' })).toBeInTheDocument();
    expect(screen.getByRole('link', { name: 'Model' })).toBeInTheDocument();
    expect(screen.getByText('home')).toBeInTheDocument();
  });

  it('shows the current username', () => {
    _render();
    expect(screen.getByText(/signed in as/i)).toBeInTheDocument();
    expect(screen.getByText('admin')).toBeInTheDocument();
  });

  it('logout button clears auth and navigates to /dashboard/login', async () => {
    _render();
    const user = userEvent.setup();
    await user.click(screen.getByTestId('logout-button'));
    expect(useAuthStore.getState().token).toBeNull();
    expect(screen.getByText('login-page')).toBeInTheDocument();
  });
});
