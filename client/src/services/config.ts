/* Centralized, build-time public configuration.
 *
 * VITE_* values are embedded in the static JavaScript and are publicly visible.
 * Only non-secret values belong here. The BFF-to-FastAPI token is NEVER a
 * VITE_* variable and stays on the server.
 */

function readEnv(name: string): string {
  const value = import.meta.env[name];
  return typeof value === 'string' ? value.trim() : '';
}

function clamp(value: number, minimum: number, maximum: number, fallback: number): number {
  if (!Number.isFinite(value)) return fallback;
  return Math.min(maximum, Math.max(minimum, value));
}

/** Public Express BFF base URL (https://api.example.com). Empty means same-origin. */
export function getApiBaseUrl(): string {
  const raw = readEnv('VITE_API_BASE_URL');
  if (!raw) return '';
  try {
    const parsed = new URL(raw);
    if (parsed.protocol !== 'https:' && parsed.protocol !== 'http:') return '';
    return raw.replace(/\/+$/, '');
  } catch {
    return '';
  }
}

/** Bounded HTTP request timeout in milliseconds (default 10s). */
export function getRequestTimeoutMs(): number {
  const raw = readEnv('VITE_REQUEST_TIMEOUT_SECONDS');
  const seconds = raw === '' ? 10 : Number(raw);
  return clamp(seconds, 1, 120, 10) * 1000;
}

/** Gentle status polling interval in milliseconds (default 30s). */
export function getStatusPollIntervalMs(): number {
  const raw = readEnv('VITE_STATUS_POLL_SECONDS');
  const seconds = raw === '' ? 30 : Number(raw);
  return clamp(seconds, 5, 300, 30) * 1000;
}

/** Static report assets respect Vite's configured base path. */
export function getReportsBasePath(): string {
  const configured = readEnv('VITE_REPORTS_BASE_URL');
  if (configured) return configured.replace(/\/+$/, '');
  const base = import.meta.env.BASE_URL || '/';
  return `${base.replace(/\/+$/, '')}/data/model-reports`;
}
