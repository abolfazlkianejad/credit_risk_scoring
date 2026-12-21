import { defineConfig, loadEnv } from 'vite';
import react from '@vitejs/plugin-react';
import tailwindcss from '@tailwindcss/vite';
import path from 'node:path';

export default defineConfig(({ mode }) => {
  // For subdirectory hosting (e.g. https://example.com/credit-risk/) set
  // VITE_BASE_PATH=/credit-risk/ before `npm run build`.
  const env = loadEnv(mode, process.cwd(), 'VITE_');
  const base = env.VITE_BASE_PATH && env.VITE_BASE_PATH.trim()
    ? env.VITE_BASE_PATH.trim()
    : '/';

  return {
    base,
    plugins: [react(), tailwindcss()],
    root: path.resolve(import.meta.dirname, 'client'),
    build: {
      outDir: path.resolve(import.meta.dirname, 'dist'),
      emptyOutDir: true,
      // Keep the 4.6 MB Plotly engine in its own lazy chunk (loaded on first chart).
      chunkSizeWarningLimit: 5000,
    },
    server: {
      host: '0.0.0.0',
      port: 3000,
      allowedHosts: true,
    },
  };
});
