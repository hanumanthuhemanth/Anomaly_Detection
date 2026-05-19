import { afterEach, beforeEach, describe, expect, it } from 'vitest';
import { render, screen } from '@testing-library/react';
import { MemoryRouter, Route, Routes } from 'react-router-dom';
import { RequireAuth } from '@/components/RequireAuth';
import { useAuthStore } from '@/store/auth';

const FUTURE = Math.floor(Date.now() / 1000) + 3600;

beforeEach(() => {
  useAuthStore.setState({ token: null, username: null, expiresAt: null });
});

afterEach(() => {
  useAuthStore.setState({ token: null, username: null, expiresAt: null });
});

function _renderAt(path: string): void {
  render(
    <MemoryRouter initialEntries={[path]}>
      <Routes>
        <Route element={<RequireAuth />}>
          <Route path="/dashboard" element={<div>protected</div>} />
        </Route>
        <Route path="/dashboard/login" element={<div>login-page</div>} />
      </Routes>
    </MemoryRouter>,
  );
}

describe('RequireAuth', () => {
  it('redirects to /dashboard/login when unauthenticated', () => {
    _renderAt('/dashboard');
    expect(screen.getByText('login-page')).toBeInTheDocument();
    expect(screen.queryByText('protected')).not.toBeInTheDocument();
  });

  it('renders the protected outlet when authenticated', () => {
    useAuthStore.setState({ token: 't', username: 'u', expiresAt: FUTURE });
    _renderAt('/dashboard');
    expect(screen.getByText('protected')).toBeInTheDocument();
  });

  it('redirects when token is expired', () => {
    useAuthStore.setState({
      token: 't',
      username: 'u',
      expiresAt: Math.floor(Date.now() / 1000) - 100,
    });
    _renderAt('/dashboard');
    expect(screen.getByText('login-page')).toBeInTheDocument();
  });
});
