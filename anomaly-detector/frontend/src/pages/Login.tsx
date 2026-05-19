import { useState, type FormEvent } from 'react';
import { useNavigate } from 'react-router-dom';
import { login as apiLogin } from '@/api/client';
import { ApiError } from '@/api/types';
import { useAuthStore } from '@/store/auth';

const NETWORK_ERROR = 'Could not reach the server. Try again in a moment.';

export function Login(): JSX.Element {
  const [username, setUsername] = useState('');
  const [password, setPassword] = useState('');
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const authLogin = useAuthStore((state) => state.login);
  const navigate = useNavigate();

  const onSubmit = async (event: FormEvent<HTMLFormElement>): Promise<void> => {
    event.preventDefault();
    if (submitting) {
      return;
    }
    const u = username.trim();
    const p = password;
    if (u.length === 0 || p.length === 0) {
      setError('Username and password are required.');
      return;
    }
    setError(null);
    setSubmitting(true);
    try {
      const { token, expires_in } = await apiLogin(u, p);
      const expiresAt = Math.floor(Date.now() / 1000) + expires_in;
      authLogin(token, u, expiresAt);
      navigate('/dashboard');
    } catch (err) {
      if (err instanceof ApiError) {
        setError(err.message);
      } else {
        setError(NETWORK_ERROR);
      }
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <main className="flex h-full items-center justify-center bg-slate-950">
      <form
        onSubmit={(e) => {
          void onSubmit(e);
        }}
        className="w-full max-w-sm space-y-4 rounded-lg border border-slate-800 bg-slate-900 p-6 shadow-xl"
        aria-labelledby="login-heading"
      >
        <h1 id="login-heading" className="text-xl font-semibold text-slate-100">
          Sign in
        </h1>

        <label className="block text-sm">
          <span className="mb-1 block text-slate-300">Username</span>
          <input
            type="text"
            name="username"
            autoComplete="username"
            required
            value={username}
            onChange={(e) => {
              setUsername(e.target.value);
            }}
            disabled={submitting}
            className="w-full rounded-md border border-slate-700 bg-slate-800 px-3 py-2 text-slate-100 outline-none focus:border-blue-500"
          />
        </label>

        <label className="block text-sm">
          <span className="mb-1 block text-slate-300">Password</span>
          <input
            type="password"
            name="password"
            autoComplete="current-password"
            required
            value={password}
            onChange={(e) => {
              setPassword(e.target.value);
            }}
            disabled={submitting}
            className="w-full rounded-md border border-slate-700 bg-slate-800 px-3 py-2 text-slate-100 outline-none focus:border-blue-500"
          />
        </label>

        {error !== null && (
          <p role="alert" className="text-sm text-red-400">
            {error}
          </p>
        )}

        <button
          type="submit"
          disabled={submitting}
          className="flex w-full items-center justify-center rounded-md bg-blue-600 px-3 py-2 text-sm font-medium text-white hover:bg-blue-500 disabled:cursor-not-allowed disabled:bg-blue-900"
        >
          {submitting ? (
            <>
              <span
                aria-hidden="true"
                className="mr-2 h-4 w-4 animate-spin rounded-full border-2 border-white border-t-transparent"
              />
              Signing in…
            </>
          ) : (
            'Sign in'
          )}
        </button>
      </form>
    </main>
  );
}
