import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { MemoryRouter, Route, Routes } from 'react-router-dom';
import { Login } from '@/pages/Login';
import { useAuthStore } from '@/store/auth';

const DASHBOARD_TEXT = 'dashboard-stub';

function renderLogin(): void {
  render(
    <MemoryRouter initialEntries={['/login']}>
      <Routes>
        <Route path="/login" element={<Login />} />
        <Route path="/dashboard" element={<div>{DASHBOARD_TEXT}</div>} />
      </Routes>
    </MemoryRouter>,
  );
}

function _jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json' },
  });
}

beforeEach(() => {
  useAuthStore.setState({ token: null, username: null, expiresAt: null });
});

afterEach(() => {
  vi.restoreAllMocks();
});

describe('Login page', () => {
  it('renders username + password inputs and submit button', () => {
    renderLogin();
    expect(screen.getByRole('textbox', { name: /username/i })).toBeInTheDocument();
    expect(screen.getByLabelText(/password/i)).toBeInTheDocument();
    expect(screen.getByRole('button', { name: /sign in/i })).toBeInTheDocument();
  });

  it('shows validation error when fields are empty on submit', async () => {
    const user = userEvent.setup();
    renderLogin();
    // The native required attribute prevents submission in real browsers; jsdom
    // does enforce it, so we bypass by submitting via the form's submit button
    // after typing whitespace.
    await user.type(screen.getByRole('textbox', { name: /username/i }), '   ');
    await user.type(screen.getByLabelText(/password/i), 'pw');
    await user.click(screen.getByRole('button', { name: /sign in/i }));
    expect(await screen.findByRole('alert')).toHaveTextContent(
      /username and password are required/i,
    );
  });

  it('on success stores token and navigates to /dashboard', async () => {
    vi.spyOn(globalThis, 'fetch').mockResolvedValue(
      _jsonResponse({ token: 'jwt-1', expires_in: 3600 }),
    );
    const user = userEvent.setup();
    renderLogin();
    await user.type(screen.getByRole('textbox', { name: /username/i }), 'admin');
    await user.type(screen.getByLabelText(/password/i), 'pw');
    await user.click(screen.getByRole('button', { name: /sign in/i }));
    await waitFor(() => {
      expect(screen.getByText(DASHBOARD_TEXT)).toBeInTheDocument();
    });
    const state = useAuthStore.getState();
    expect(state.token).toBe('jwt-1');
    expect(state.username).toBe('admin');
    expect(state.expiresAt).toBeGreaterThan(Math.floor(Date.now() / 1000));
  });

  it('renders the API error message on 401', async () => {
    vi.spyOn(globalThis, 'fetch').mockResolvedValue(
      _jsonResponse({ detail: 'invalid credentials' }, 401),
    );
    const user = userEvent.setup();
    renderLogin();
    await user.type(screen.getByRole('textbox', { name: /username/i }), 'admin');
    await user.type(screen.getByLabelText(/password/i), 'wrong');
    await user.click(screen.getByRole('button', { name: /sign in/i }));
    expect(await screen.findByRole('alert')).toHaveTextContent(/invalid credentials/i);
    expect(useAuthStore.getState().token).toBeNull();
  });

  it('shows friendly error when the network rejects', async () => {
    vi.spyOn(globalThis, 'fetch').mockRejectedValue(new TypeError('Failed to fetch'));
    const user = userEvent.setup();
    renderLogin();
    await user.type(screen.getByRole('textbox', { name: /username/i }), 'admin');
    await user.type(screen.getByLabelText(/password/i), 'pw');
    await user.click(screen.getByRole('button', { name: /sign in/i }));
    expect(await screen.findByRole('alert')).toHaveTextContent(/could not reach the server/i);
  });

  it('disables submit + shows spinner while submitting', async () => {
    let resolveFetch: ((value: Response) => void) | undefined;
    vi.spyOn(globalThis, 'fetch').mockReturnValue(
      new Promise<Response>((resolve) => {
        resolveFetch = resolve;
      }),
    );
    const user = userEvent.setup();
    renderLogin();
    await user.type(screen.getByRole('textbox', { name: /username/i }), 'admin');
    await user.type(screen.getByLabelText(/password/i), 'pw');
    await user.click(screen.getByRole('button', { name: /sign in/i }));
    const button = screen.getByRole('button', { name: /signing in/i });
    expect(button).toBeDisabled();
    resolveFetch?.(_jsonResponse({ token: 'X', expires_in: 100 }));
    await waitFor(() => {
      expect(screen.getByText(DASHBOARD_TEXT)).toBeInTheDocument();
    });
  });

  it('submits when the user presses Enter inside a field', async () => {
    vi.spyOn(globalThis, 'fetch').mockResolvedValue(
      _jsonResponse({ token: 'enter-jwt', expires_in: 3600 }),
    );
    const user = userEvent.setup();
    renderLogin();
    await user.type(screen.getByRole('textbox', { name: /username/i }), 'admin');
    const pw = screen.getByLabelText(/password/i);
    await user.type(pw, 'pw{Enter}');
    await waitFor(() => {
      expect(screen.getByText(DASHBOARD_TEXT)).toBeInTheDocument();
    });
    expect(useAuthStore.getState().token).toBe('enter-jwt');
  });
});
