import express, { type NextFunction, type Request, type Response } from 'express';
import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';
import { pathToFileURL } from 'node:url';
import {
  APP_API_TITLE,
  CANONICAL_SAMPLE_DEFAULT_PROBABILITY,
  PROJECT_VERSION,
  isSameAsSampleCustomer,
  validateCustomerRequest,
  type CustomerRiskRequest,
  type DemoPredictionResponse,
  type ErrorResponse,
  type HealthResponse,
  type ModelInfoResponse,
  type SystemStatusResponse,
  type ValidationIssue,
} from './shared/creditRiskSchema.ts';

const PORT = Number(process.env.PORT || 3000);
const HOST = '0.0.0.0';

const APP_DESCRIPTION =
  'Backend-for-frontend (BFF) proxy for the Python FastAPI Credit Risk Scoring API. Proxies inference requests to FastAPI when API_BASE_URL is configured and never executes local ML inference.';

const DEFAULT_SELECTED_THRESHOLD_PATH = path.resolve(
  import.meta.dirname,
  'client/public/data/model-reports/selected_threshold.json'
);

const FALLBACK_DIST_THRESHOLD_PATH = path.resolve(
  import.meta.dirname,
  'dist/data/model-reports/selected_threshold.json'
);

export interface BffAppOptions {
  apiBaseUrl?: string;
  requestTimeoutMs?: number;
  selectedThresholdPath?: string;
  fetchImpl?: typeof fetch;
  enableLogging?: boolean;
  allowedOrigins?: string[];
  /** Optional shared secret sent to FastAPI as `X-BFF-Token` (server-side only). */
  upstreamToken?: string;
  /** Max /api requests per client IP within the fixed window (default 60). */
  rateLimitMax?: number;
  /** Rate-limit window length in ms (default 60_000). */
  rateLimitWindowMs?: number;
}

function resolveUpstreamToken(override?: string): string {
  const value = (override !== undefined ? override : process.env.BFF_UPSTREAM_TOKEN || '').trim();
  return value;
}

function resolvePositiveInt(envName: string, fallback: number): number {
  const parsed = Number(process.env[envName] || '');
  return Number.isInteger(parsed) && parsed > 0 ? parsed : fallback;
}

function getLogLevel(): string {
  return (process.env.LOG_LEVEL || 'INFO').toUpperCase();
}

function resolveApiBaseUrl(override?: string): string {
  const raw = (override !== undefined ? override : process.env.API_BASE_URL || '').trim();
  if (!raw) return '';
  try {
    const parsed = new URL(raw);
    if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') {
      return '';
    }
    return raw.replace(/\/+$/, '');
  } catch {
    return '';
  }
}

function resolveRequestTimeoutMs(override?: number): number {
  if (typeof override === 'number' && Number.isFinite(override) && override > 0) {
    return override;
  }
  const parsed = Number(process.env.REQUEST_TIMEOUT_SECONDS || '10');
  if (!Number.isFinite(parsed) || parsed <= 0) return 10_000;
  return parsed * 1000;
}

export function readCanonicalReportThreshold(
  reportPath?: string
): number | null {
  const candidates = reportPath
    ? [reportPath]
    : [DEFAULT_SELECTED_THRESHOLD_PATH, FALLBACK_DIST_THRESHOLD_PATH];

  for (const candidatePath of candidates) {
    try {
      const raw = fs.readFileSync(candidatePath, 'utf-8');
      const parsed = JSON.parse(raw) as { selected_threshold?: unknown };
      if (
        typeof parsed.selected_threshold === 'number' &&
        Number.isFinite(parsed.selected_threshold) &&
        parsed.selected_threshold > 0 &&
        parsed.selected_threshold < 1
      ) {
        return parsed.selected_threshold;
      }
    } catch {
      // Try next candidate path
    }
  }
  return null;
}

function createLogger(enabled: boolean) {
  return {
    info(message: string, extra?: Record<string, unknown>) {
      if (!enabled) return;
      const level = getLogLevel();
      if (level === 'ERROR' || level === 'WARNING') return;
      console.log(JSON.stringify({ level: 'INFO', message, ...(extra || {}) }));
    },
    warning(message: string, extra?: Record<string, unknown>) {
      if (!enabled) return;
      if (getLogLevel() === 'ERROR') return;
      console.warn(JSON.stringify({ level: 'WARNING', message, ...(extra || {}) }));
    },
    error(message: string, extra?: Record<string, unknown>) {
      if (!enabled) return;
      console.error(JSON.stringify({ level: 'ERROR', message, ...(extra || {}) }));
    },
  };
}

function sendErrorResponse(
  res: Response,
  statusCode: number,
  code: string,
  message: string,
  details?: ValidationIssue[]
) {
  const payload: ErrorResponse = {
    error: {
      code,
      message,
      ...(details && details.length > 0 ? { details } : {}),
    },
  };
  return res.status(statusCode).json(payload);
}

export function buildDemoPreview(
  customer: CustomerRiskRequest,
  threshold: number
): DemoPredictionResponse {
  if (isSameAsSampleCustomer(customer)) {
    const prob = CANONICAL_SAMPLE_DEFAULT_PROBABILITY;
    return {
      default_probability: prob,
      risk_level: prob >= threshold ? 'HIGH_RISK' : 'LOW_RISK',
      decision_threshold: threshold,
      is_demo: true,
      demo_mode_type: 'canonical_sample',
      demo_notice:
        'DEMO MODE — NOT A LIVE ML PREDICTION: Displaying the documented calibrated repository sample output (0.1634) against the canonical report threshold.',
    };
  }

  return {
    default_probability: null,
    risk_level: null,
    decision_threshold: threshold,
    is_demo: true,
    demo_mode_type: 'non_predictive_preview',
    demo_notice:
      'DEMO MODE — NOT A LIVE ML PREDICTION: Custom applicant inputs are validated against the 11-feature API schema only. No probability or risk score is generated without a connected LIVE FastAPI model backend.',
  };
}

function sanitizeUpstreamError(body: unknown, fallbackStatus: number): ErrorResponse | null {
  if (!body || typeof body !== 'object' || Array.isArray(body)) return null;
  const record = body as Record<string, unknown>;
  if (record.error && typeof record.error === 'object' && !Array.isArray(record.error)) {
    const errObj = record.error as Record<string, unknown>;
    if (typeof errObj.code === 'string' && typeof errObj.message === 'string') {
      const details = Array.isArray(errObj.details)
        ? errObj.details.filter(
            (d): d is ValidationIssue =>
              Boolean(d) &&
              typeof d === 'object' &&
              typeof (d as ValidationIssue).field === 'string' &&
              typeof (d as ValidationIssue).message === 'string' &&
              typeof (d as ValidationIssue).type === 'string'
          )
        : undefined;
      return {
        error: {
          code: errObj.code,
          message: errObj.message,
          ...(details && details.length > 0 ? { details } : {}),
        },
      };
    }
  }
  if (typeof record.detail === 'string' && record.detail) {
    return {
      error: {
        code: fallbackStatus >= 500 ? 'UPSTREAM_ERROR' : 'HTTP_ERROR',
        message: record.detail,
      },
    };
  }
  return null;
}

export function createBffApp(options: BffAppOptions = {}) {
  const app = express();
  app.disable('x-powered-by');
  app.set('trust proxy', 1);

  const fetchImpl = options.fetchImpl ?? fetch;
  const thresholdReportPath = options.selectedThresholdPath;
  const logger = createLogger(options.enableLogging ?? true);
  const upstreamToken = resolveUpstreamToken(options.upstreamToken);
  const rateLimitMax = options.rateLimitMax ?? resolvePositiveInt('RATE_LIMIT_MAX', 60);
  const rateLimitWindowMs =
    options.rateLimitWindowMs ?? resolvePositiveInt('RATE_LIMIT_WINDOW_MS', 60_000);
  const rateLimitBuckets = new Map<string, { count: number; resetAt: number }>();

  const getApiBaseUrl = () => resolveApiBaseUrl(options.apiBaseUrl);
  const getTimeoutMs = () => resolveRequestTimeoutMs(options.requestTimeoutMs);

  async function fetchUpstreamJson(
    apiBaseUrl: string,
    endpointPath: string,
    init?: RequestInit
  ): Promise<{ status: number; ok: boolean; body: unknown }> {
    const timeoutMs = getTimeoutMs();
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), timeoutMs);

    try {
      const headers = new Headers(init?.headers);
      headers.set('Accept', 'application/json');
      if (upstreamToken) headers.set('X-BFF-Token', upstreamToken);
      const upstreamRes = await fetchImpl(`${apiBaseUrl}${endpointPath}`, {
        ...init,
        headers,
        signal: controller.signal,
      });
      const text = await upstreamRes.text();
      let body: unknown = null;
      try {
        body = text ? JSON.parse(text) : null;
      } catch {
        body = null;
      }
      return {
        status: upstreamRes.status,
        ok: upstreamRes.ok,
        body,
      };
    } finally {
      clearTimeout(timer);
    }
  }

  // Same-origin / configured-origin CORS, security headers, and fixed-window
  // per-IP rate limiting for /api routes (no extra dependencies required).
  app.use('/api', (req: Request, res: Response, next: NextFunction) => {
    res.setHeader('X-Content-Type-Options', 'nosniff');
    res.setHeader('X-Frame-Options', 'DENY');
    res.setHeader('Referrer-Policy', 'no-referrer');
    res.setHeader('X-XSS-Protection', '0');
    res.setHeader(
      'Content-Security-Policy',
      "default-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; script-src 'self'; connect-src 'self'; frame-ancestors 'none'"
    );
    res.setHeader('Cache-Control', 'no-store');

    const now = Date.now();
    const clientIp =
      (req.headers['x-forwarded-for'] as string | undefined)?.split(',')[0]?.trim() ||
      req.ip ||
      'unknown';
    const bucket = rateLimitBuckets.get(clientIp);
    if (!bucket || now >= bucket.resetAt) {
      rateLimitBuckets.set(clientIp, { count: 1, resetAt: now + rateLimitWindowMs });
    } else if (bucket.count >= rateLimitMax) {
      res.setHeader('Retry-After', String(Math.ceil((bucket.resetAt - now) / 1000)));
      return sendErrorResponse(
        res,
        429,
        'RATE_LIMITED',
        'Too many requests. Please retry shortly.'
      );
    } else {
      bucket.count += 1;
    }
    // Bound memory: evict expired buckets periodically.
    if (rateLimitBuckets.size > 5_000) {
      for (const [key, value] of rateLimitBuckets) {
        if (now >= value.resetAt) rateLimitBuckets.delete(key);
      }
    }

    const origin = req.headers.origin;
    const host = req.get('x-forwarded-host') || req.get('host') || '';
    const allowedConfigured = (
      options.allowedOrigins ??
      (process.env.ALLOWED_ORIGINS || '')
        .split(',')
        .map((s) => s.trim())
        .filter(Boolean)
    );

    if (origin) {
      let originHost = '';
      let validProtocol = false;
      try {
        const parsedOrigin = new URL(origin);
        validProtocol = parsedOrigin.protocol === 'http:' || parsedOrigin.protocol === 'https:';
        originHost = validProtocol ? parsedOrigin.host : '';
      } catch {
        originHost = '';
      }
      const isSameHost = Boolean(validProtocol && originHost && host && originHost === host);
      const isExplicitlyAllowed = validProtocol && allowedConfigured.includes(origin);

      res.setHeader('Vary', 'Origin');
      if (isSameHost || isExplicitlyAllowed) {
        res.setHeader('Access-Control-Allow-Origin', origin);
        res.setHeader('Access-Control-Allow-Methods', 'GET,POST,OPTIONS');
        res.setHeader('Access-Control-Allow-Headers', 'Content-Type');
      } else if (req.method !== 'GET' && req.method !== 'HEAD') {
        return sendErrorResponse(
          res,
          403,
          'CORS_ORIGIN_FORBIDDEN',
          'Cross-origin API requests from this origin are not permitted.'
        );
      }
    }

    if (req.method === 'OPTIONS') {
      return res.status(204).end();
    }
    return next();
  });

  // Privacy-safe request logging (never logs customer bodies, API_BASE_URL, or secrets)
  app.use((req: Request, res: Response, next: NextFunction) => {
    const started = performance.now();
    res.on('finish', () => {
      const durationMs = Number((performance.now() - started).toFixed(2));
      logger.info('API request completed', {
        method: req.method,
        path: req.path,
        status_code: res.statusCode,
        duration_ms: durationMs,
      });
    });
    next();
  });

  app.use(express.json({ limit: '64kb' }));

  // Malformed JSON error handler
  app.use((err: unknown, req: Request, res: Response, next: NextFunction) => {
    if (
      err instanceof SyntaxError &&
      typeof (err as unknown as { status?: number }).status === 'number' &&
      (err as unknown as { status: number }).status === 400
    ) {
      logger.warning('API malformed JSON body', {
        method: req.method,
        path: req.path,
      });
      return sendErrorResponse(
        res,
        422,
        'VALIDATION_ERROR',
        'Request validation failed. Check the request fields and try again.',
        [
          {
            field: 'body',
            message: 'Malformed JSON request body.',
            type: 'json_invalid',
          },
        ]
      );
    }
    return next(err);
  });

  const handleRootInfo = (_req: Request, res: Response) => {
    res.json({
      name: APP_API_TITLE,
      version: PROJECT_VERSION,
      description: APP_DESCRIPTION,
      docs_url: '/docs',
      openapi_url: '/openapi.json',
      health_url: '/health',
      model_info_url: '/model/info',
      predict_url: '/predict',
    });
  };

  const handleStatus = async (_req: Request, res: Response) => {
    const apiBaseUrl = getApiBaseUrl();
    const reportThreshold = readCanonicalReportThreshold(thresholdReportPath);

    if (!apiBaseUrl) {
      const payload: SystemStatusResponse = {
        mode: 'UNAVAILABLE',
        fastapi_configured: false,
        fastapi_reachable: false,
        model_loaded: false,
        model_artifact_available: false,
        decision_threshold: reportThreshold,
        threshold_source: reportThreshold !== null ? 'canonical_report' : 'unavailable',
        project_version: PROJECT_VERSION,
        message:
          'FastAPI backend is not configured on the server (API_BASE_URL is unset). LIVE predictions are unavailable.',
      };
      return res.json(payload);
    }

    try {
      const healthUpstream = await fetchUpstreamJson(apiBaseUrl, '/health');
      if (!healthUpstream.ok || !healthUpstream.body || typeof healthUpstream.body !== 'object') {
        const payload: SystemStatusResponse = {
          mode: 'UNAVAILABLE',
          fastapi_configured: true,
          fastapi_reachable: false,
          model_loaded: false,
          model_artifact_available: false,
          decision_threshold: reportThreshold,
          threshold_source: reportThreshold !== null ? 'canonical_report' : 'unavailable',
          project_version: PROJECT_VERSION,
          message: `Configured FastAPI backend returned HTTP ${healthUpstream.status} on /health.`,
        };
        return res.json(payload);
      }

      const health = healthUpstream.body as Partial<HealthResponse>;
      const modelLoaded = Boolean(health.model_loaded);
      const artifactAvailable = Boolean(health.model_artifact_available);

      if (!modelLoaded || !artifactAvailable) {
        const payload: SystemStatusResponse = {
          mode: 'UNAVAILABLE',
          fastapi_configured: true,
          fastapi_reachable: true,
          model_loaded: modelLoaded,
          model_artifact_available: artifactAvailable,
          decision_threshold: reportThreshold,
          threshold_source: reportThreshold !== null ? 'canonical_report' : 'unavailable',
          project_version:
            typeof health.project_version === 'string' ? health.project_version : PROJECT_VERSION,
          message:
            'FastAPI backend is reachable in degraded mode, but model artifacts are not loaded (503 MODEL_NOT_READY).',
        };
        return res.json(payload);
      }

      let liveThreshold: number | null = null;
      try {
        const infoUpstream = await fetchUpstreamJson(apiBaseUrl, '/model/info');
        if (infoUpstream.ok && infoUpstream.body && typeof infoUpstream.body === 'object') {
          const info = infoUpstream.body as Partial<ModelInfoResponse>;
          if (
            typeof info.decision_threshold === 'number' &&
            Number.isFinite(info.decision_threshold) &&
            info.decision_threshold > 0 &&
            info.decision_threshold < 1
          ) {
            liveThreshold = info.decision_threshold;
          }
        }
      } catch {
        liveThreshold = null;
      }

      const resolvedThreshold = liveThreshold ?? reportThreshold;
      const payload: SystemStatusResponse = {
        mode: 'LIVE',
        fastapi_configured: true,
        fastapi_reachable: true,
        model_loaded: true,
        model_artifact_available: true,
        decision_threshold: resolvedThreshold,
        threshold_source:
          liveThreshold !== null
            ? 'live_backend'
            : reportThreshold !== null
              ? 'canonical_report'
              : 'unavailable',
        project_version:
          typeof health.project_version === 'string' ? health.project_version : PROJECT_VERSION,
        message: 'Connected to live Python FastAPI backend with loaded model bundle.',
      };
      return res.json(payload);
    } catch {
      const payload: SystemStatusResponse = {
        mode: 'UNAVAILABLE',
        fastapi_configured: true,
        fastapi_reachable: false,
        model_loaded: false,
        model_artifact_available: false,
        decision_threshold: reportThreshold,
        threshold_source: reportThreshold !== null ? 'canonical_report' : 'unavailable',
        project_version: PROJECT_VERSION,
        message: 'Configured FastAPI backend is unreachable or timed out.',
      };
      return res.json(payload);
    }
  };

  const handleHealth = async (_req: Request, res: Response) => {
    const apiBaseUrl = getApiBaseUrl();
    if (!apiBaseUrl) {
      const response: HealthResponse = {
        status: 'degraded',
        api_status: 'proxy_unconfigured',
        model_loaded: false,
        model_artifact_available: false,
        project_version: PROJECT_VERSION,
      };
      return res.json(response);
    }

    try {
      const upstream = await fetchUpstreamJson(apiBaseUrl, '/health');
      if (!upstream.ok) {
        const safeErr = sanitizeUpstreamError(upstream.body, upstream.status);
        if (safeErr) {
          return res.status(upstream.status).json(safeErr);
        }
        return sendErrorResponse(
          res,
          502,
          'UPSTREAM_INVALID_RESPONSE',
          'FastAPI /health returned an invalid error response.'
        );
      }
      if (upstream.body && typeof upstream.body === 'object' && !Array.isArray(upstream.body)) {
        const h = upstream.body as Record<string, unknown>;
        if (
          (h.status === 'healthy' || h.status === 'degraded') &&
          typeof h.api_status === 'string' &&
          typeof h.model_loaded === 'boolean' &&
          typeof h.model_artifact_available === 'boolean' &&
          typeof h.project_version === 'string'
        ) {
          return res.status(upstream.status).json({
            status: h.status,
            api_status: h.api_status,
            model_loaded: h.model_loaded,
            model_artifact_available: h.model_artifact_available,
            project_version: h.project_version,
          });
        }
      }
      return sendErrorResponse(
        res,
        502,
        'UPSTREAM_INVALID_RESPONSE',
        'FastAPI /health returned an invalid response.'
      );
    } catch {
      return sendErrorResponse(
        res,
        503,
        'LIVE_BACKEND_UNAVAILABLE',
        'Cannot reach configured FastAPI backend.'
      );
    }
  };

  const handleModelInfo = async (_req: Request, res: Response) => {
    const apiBaseUrl = getApiBaseUrl();
    if (!apiBaseUrl) {
      return sendErrorResponse(
        res,
        503,
        'MODEL_NOT_READY',
        'Live FastAPI backend is not configured (API_BASE_URL is unset).'
      );
    }

    try {
      const upstream = await fetchUpstreamJson(apiBaseUrl, '/model/info');
      if (!upstream.ok) {
        const safeErr = sanitizeUpstreamError(upstream.body, upstream.status);
        if (safeErr) {
          return res.status(upstream.status).json(safeErr);
        }
        return sendErrorResponse(
          res,
          502,
          'UPSTREAM_INVALID_RESPONSE',
          'FastAPI /model/info returned an invalid error response.'
        );
      }
      if (upstream.body && typeof upstream.body === 'object' && !Array.isArray(upstream.body)) {
        const info = upstream.body as Record<string, unknown>;
        if (
          typeof info.model_type === 'string' &&
          typeof info.project_version === 'string' &&
          typeof info.raw_feature_count === 'number' &&
          typeof info.processed_feature_count === 'number' &&
          typeof info.decision_threshold === 'number' &&
          Number.isFinite(info.decision_threshold) &&
          info.decision_threshold > 0 &&
          info.decision_threshold < 1
        ) {
          return res.status(upstream.status).json({
            model_type: info.model_type,
            project_version: info.project_version,
            raw_feature_count: info.raw_feature_count,
            processed_feature_count: info.processed_feature_count,
            decision_threshold: info.decision_threshold,
          });
        }
      }
      return sendErrorResponse(
        res,
        502,
        'UPSTREAM_INVALID_RESPONSE',
        'FastAPI /model/info returned an invalid response.'
      );
    } catch {
      return sendErrorResponse(
        res,
        503,
        'LIVE_BACKEND_UNAVAILABLE',
        'Cannot reach configured FastAPI backend.'
      );
    }
  };

  const handlePredict = async (req: Request, res: Response) => {
    const requestId = crypto.randomUUID().replace(/-/g, '');
    logger.info('Live prediction proxy request received', { request_id: requestId });

    const validation = validateCustomerRequest(req.body);
    if (!validation.valid) {
      logger.warning('API request validation error', {
        method: req.method,
        path: req.path,
        error_count: validation.details.length,
      });
      return sendErrorResponse(
        res,
        422,
        'VALIDATION_ERROR',
        'Request validation failed. Check the request fields and try again.',
        validation.details
      );
    }

    const apiBaseUrl = getApiBaseUrl();
    if (!apiBaseUrl) {
      logger.warning('Live prediction rejected: API_BASE_URL unset', { request_id: requestId });
      return sendErrorResponse(
        res,
        503,
        'LIVE_BACKEND_UNAVAILABLE',
        'Live FastAPI backend is not configured (API_BASE_URL is unset). Real predictions are unavailable.'
      );
    }

    try {
      const upstream = await fetchUpstreamJson(apiBaseUrl, '/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(validation.data),
      });

      if (!upstream.ok) {
        const safeErr = sanitizeUpstreamError(upstream.body, upstream.status);
        if (safeErr) {
          return res.status(upstream.status).json(safeErr);
        }
        return sendErrorResponse(
          res,
          502,
          'UPSTREAM_INVALID_RESPONSE',
          'FastAPI /predict returned an invalid error response.'
        );
      }

      if (upstream.body && typeof upstream.body === 'object' && !Array.isArray(upstream.body)) {
        const pred = upstream.body as Record<string, unknown>;
        if (
          typeof pred.default_probability === 'number' &&
          Number.isFinite(pred.default_probability) &&
          pred.default_probability >= 0 &&
          pred.default_probability <= 1 &&
          (pred.risk_level === 'LOW_RISK' || pred.risk_level === 'HIGH_RISK') &&
          typeof pred.decision_threshold === 'number' &&
          Number.isFinite(pred.decision_threshold) &&
          pred.decision_threshold > 0 &&
          pred.decision_threshold < 1
        ) {
          return res.status(upstream.status).json({
            default_probability: pred.default_probability,
            risk_level: pred.risk_level,
            decision_threshold: pred.decision_threshold,
          });
        }
      }
      return sendErrorResponse(
        res,
        502,
        'UPSTREAM_INVALID_RESPONSE',
        'FastAPI /predict returned an invalid response.'
      );
    } catch (err) {
      logger.error('Upstream FastAPI prediction failed', {
        request_id: requestId,
        error_type: err instanceof Error ? err.name : 'UpstreamError',
      });
      return sendErrorResponse(
        res,
        503,
        'LIVE_BACKEND_UNAVAILABLE',
        'Cannot reach configured FastAPI backend for prediction.'
      );
    }
  };

  const handleDemoPredict = (req: Request, res: Response) => {
    const validation = validateCustomerRequest(req.body);
    if (!validation.valid) {
      return sendErrorResponse(
        res,
        422,
        'VALIDATION_ERROR',
        'Request validation failed. Check the request fields and try again.',
        validation.details
      );
    }

    const canonicalThreshold = readCanonicalReportThreshold(thresholdReportPath);
    if (canonicalThreshold === null) {
      return sendErrorResponse(
        res,
        503,
        'DEMO_THRESHOLD_UNAVAILABLE',
        'Canonical threshold report (selected_threshold.json) is missing or invalid.'
      );
    }

    return res.json(buildDemoPreview(validation.data, canonicalThreshold));
  };

  const handleOpenApi = (_req: Request, res: Response) => {
    res.json({
      openapi: '3.1.0',
      info: {
        title: APP_API_TITLE,
        description: APP_DESCRIPTION,
        version: PROJECT_VERSION,
      },
      paths: {
        '/api/status': { get: { summary: 'BFF live/unavailable status and dynamic threshold' } },
        '/api/health': { get: { summary: 'Proxied FastAPI health check' } },
        '/api/model/info': { get: { summary: 'Proxied FastAPI model metadata' } },
        '/api/predict': { post: { summary: 'Proxied FastAPI prediction (LIVE mode only)' } },
        '/api/demo/predict': {
          post: { summary: 'Explicit non-live DEMO mode canonical sample & schema preview' },
        },
      },
    });
  };

  app.get('/api', handleRootInfo);
  app.get('/api/info', handleRootInfo);
  app.get('/api/status', handleStatus);
  app.get('/health', handleHealth);
  app.get('/api/health', handleHealth);
  app.get('/model/info', handleModelInfo);
  app.get('/api/model/info', handleModelInfo);
  app.post('/predict', handlePredict);
  app.post('/api/predict', handlePredict);
  app.post('/api/demo/predict', handleDemoPredict);
  app.get('/openapi.json', handleOpenApi);
  app.get('/api/openapi.json', handleOpenApi);

  app.use('/api', (_req: Request, res: Response) => {
    sendErrorResponse(res, 404, 'HTTP_ERROR', 'Not Found');
  });

  return app;
}

export async function startServer() {
  const app = createBffApp();
  const logger = createLogger(true);

  const initialApiBaseUrl = resolveApiBaseUrl();
  logger.info('BFF proxy server initialized', {
    fastapi_configured: initialApiBaseUrl.length > 0,
    canonical_report_threshold: readCanonicalReportThreshold(),
  });

  if (process.env.NODE_ENV !== 'production') {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(import.meta.dirname, 'dist');
    app.use(express.static(distDir));
    app.use((_req: Request, res: Response) => {
      const indexFile = path.join(distDir, 'index.html');
      if (fs.existsSync(indexFile)) {
        res.sendFile(indexFile);
      } else {
        res.status(404).send('Frontend build not found.');
      }
    });
  }

  app.use((err: unknown, req: Request, res: Response, _next: NextFunction) => {
    logger.error('Unhandled API error', {
      method: req.method,
      path: req.path,
      error_type: err instanceof Error ? err.name : 'UnknownError',
    });
    sendErrorResponse(
      res,
      500,
      'INTERNAL_SERVER_ERROR',
      'An internal server error occurred. Please try again later.'
    );
  });

  return app.listen(PORT, HOST, () => {
    logger.info(`Credit Risk Scoring BFF listening on http://${HOST}:${PORT}`);
  });
}

const isDirectExecution =
  typeof process.argv[1] === 'string' &&
  import.meta.url === pathToFileURL(path.resolve(process.argv[1])).href;

if (isDirectExecution) {
  void startServer();
}
