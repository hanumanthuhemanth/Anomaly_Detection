import { create } from 'zustand';

export type AuthState = {
  token: string | null;
  username: string | null;
  expiresAt: number | null;
  login: (token: string, username: string, expiresAt: number) => void;
  logout: () => void;
  isAuthenticated: () => boolean;
};

export const useAuthStore = create<AuthState>((set, get) => ({
  token: null,
  username: null,
  expiresAt: null,
  login: (token, username, expiresAt) => {
    set({ token, username, expiresAt });
  },
  logout: () => {
    set({ token: null, username: null, expiresAt: null });
  },
  isAuthenticated: () => {
    const { token, expiresAt } = get();
    if (token === null || expiresAt === null) {
      return false;
    }
    return expiresAt > Math.floor(Date.now() / 1000);
  },
}));
