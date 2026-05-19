import { afterEach, describe, expect, it, vi } from 'vitest';
import { useAuthStore } from '@/store/auth';

const RESET_STATE = {
  token: null,
  username: null,
  expiresAt: null,
};

afterEach(() => {
  useAuthStore.setState(RESET_STATE);
  vi.useRealTimers();
});

describe('useAuthStore', () => {
  it('starts logged out', () => {
    const { token, username, expiresAt, isAuthenticated } = useAuthStore.getState();
    expect(token).toBeNull();
    expect(username).toBeNull();
    expect(expiresAt).toBeNull();
    expect(isAuthenticated()).toBe(false);
  });

  it('records token+username on login', () => {
    const now = Math.floor(Date.now() / 1000);
    useAuthStore.getState().login('jwt-token', 'admin', now + 3600);
    const state = useAuthStore.getState();
    expect(state.token).toBe('jwt-token');
    expect(state.username).toBe('admin');
    expect(state.expiresAt).toBe(now + 3600);
    expect(state.isAuthenticated()).toBe(true);
  });

  it('logout clears state', () => {
    const now = Math.floor(Date.now() / 1000);
    const { login, logout } = useAuthStore.getState();
    login('jwt-token', 'admin', now + 3600);
    expect(useAuthStore.getState().isAuthenticated()).toBe(true);
    logout();
    const state = useAuthStore.getState();
    expect(state.token).toBeNull();
    expect(state.username).toBeNull();
    expect(state.expiresAt).toBeNull();
    expect(state.isAuthenticated()).toBe(false);
  });

  it('isAuthenticated returns false for expired token', () => {
    vi.useFakeTimers();
    vi.setSystemTime(new Date(2026, 0, 1, 10, 0, 0));
    const past = Math.floor(Date.now() / 1000) - 10;
    useAuthStore.getState().login('jwt', 'admin', past);
    expect(useAuthStore.getState().isAuthenticated()).toBe(false);
  });

  it('isAuthenticated returns false when token is null even if expiresAt set', () => {
    useAuthStore.setState({ token: null, username: 'x', expiresAt: 9_999_999_999 });
    expect(useAuthStore.getState().isAuthenticated()).toBe(false);
  });

  it('isAuthenticated returns false when expiresAt is null even if token set', () => {
    useAuthStore.setState({ token: 't', username: 'x', expiresAt: null });
    expect(useAuthStore.getState().isAuthenticated()).toBe(false);
  });

  it('login overwrites previous credentials', () => {
    const future = Math.floor(Date.now() / 1000) + 3600;
    useAuthStore.getState().login('first-token', 'first-user', future);
    useAuthStore.getState().login('second-token', 'second-user', future + 100);
    const state = useAuthStore.getState();
    expect(state.token).toBe('second-token');
    expect(state.username).toBe('second-user');
    expect(state.expiresAt).toBe(future + 100);
  });
});
