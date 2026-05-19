import path from 'node:path';
import type { IncomingMessage } from 'node:http';
import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

// API and SPA share the /dashboard prefix in production; in dev we proxy
// XHR/fetch requests to the FastAPI backend on :8000 but let HTML
// navigations fall through to Vite's SPA fallback so React Router can
// render /dashboard/login, /dashboard/model, etc.
function _bypassHtmlNavigation(req: IncomingMessage): string | null {
  const accept = req.headers.accept ?? '';
  if (accept.includes('text/html')) {
    return req.url ?? null;
  }
  return null;
}

export default defineConfig({
  plugins: [react()],
  resolve: {
    alias: {
      '@': path.resolve(__dirname, './src'),
    },
  },
  server: {
    port: 5173,
    proxy: {
      '/dashboard': {
        target: 'http://localhost:8000',
        changeOrigin: true,
        bypass: _bypassHtmlNavigation,
      },
      '/auth': 'http://localhost:8000',
    },
  },
  build: {
    outDir: 'dist',
    sourcemap: true,
  },
});
