# WordPress Shared-Hosting Deployment (Static React Build)

This guide deploys the React dashboard as **static files only**. The WordPress
host never runs Node.js, Express, Python, Docker, or any background process.

Public architecture:

```text
Browser (HTTPS)
  -> WordPress host: React static files from dist/
  -> HTTPS fetch to public Express BFF (VITE_API_BASE_URL)
  -> private network: Express BFF -> FastAPI -> model bundle
```

FastAPI is **never** called directly by the browser. The BFF-to-FastAPI token
(`BFF_UPSTREAM_TOKEN`) stays on the backend services and is never a `VITE_*`
variable.

## 1. Build locally

```powershell
# From the repository root
npm install
Copy-Item deployment\wordpress\.env.example .env.frontend
# Edit .env.frontend for your public BFF URL and base path, then:
$env:VITE_API_BASE_URL = "https://api.example.com"
$env:VITE_BASE_PATH = "/credit-risk/"   # omit for subdomain/root
npm run verify                          # tsc, ESLint, Vitest, Vite build
```

PowerShell sets environment variables per process only; export them in the
same shell that runs `npm run build`. CI/CD should inject them as build secrets.

## 2. Upload only these files

Upload the **contents** of `dist/` (not the `dist` folder itself):

```text
dist/index.html
dist/assets/index-*.css
dist/assets/index-*.js
dist/assets/plotly.min-*.js         # lazy-loaded on first chart
dist/data/model-reports/*.json
dist/data/model-reports/*.csv
```

Recommended target: `public_html/credit-risk/` (or the document root for a
dedicated subdomain such as `risk.example.com`).

Do **not** upload: `node_modules/`, `src/`, `server.ts`, `src/api/`, `models/`,
`data/`, `.env*`, `package.json`, `bun.lock`, or any Python file.

## 3. Configure the public API URL

Rebuild with `VITE_API_BASE_URL=https://api.example.com`. The value is embedded
in the JS bundle; changing it requires a rebuild and re-upload. It must be a
valid `http(s)` URL. Same-origin deployments may leave it empty.

## 4. CORS on the public BFF

Set the BFF's `ALLOWED_ORIGINS` to the exact frontend origin(s):

```text
ALLOWED_ORIGINS=https://example.com,https://www.example.com
```

Do not use a wildcard origin. The BFF rejects cross-origin non-GET requests
from unlisted origins.

## 5. Subdirectory deployment

Set `VITE_BASE_PATH=/credit-risk/` before building. Verify `dist/index.html`
references `/credit-risk/assets/...` and that report fetches use
`/credit-risk/data/model-reports/...`. If the host supports `.htaccess`,
upload `deployment/wordpress/.htaccess.example` to the app directory (rename to
`.htaccess`) so direct refreshes of any view fall back to `index.html`. The app
uses component state, not React Router, so unknown paths are harmless, but the
fallback avoids 404s on hard refresh. Do not overwrite the root WordPress
`.htaccess`.

## 6. HTTPS

Enable free SSL/TLS in the hosting control panel and force HTTPS. The frontend
makes only same-origin BFF calls; no mixed content occurs when the BFF URL is
HTTPS. Do not embed credentials in the frontend.

## 7. Security headers (where supported)

If the host permits, copy the `Content-Security-Policy` and other headers from
`.htaccess.example`. Replace `https://api.example.com` in `connect-src` with
your BFF origin. WordPress plugins or host-level header settings may override
these; verify with browser developer tools. The app does not use inline scripts
or `eval`, so `script-src 'self'` is sufficient. `style-src 'self' 'unsafe-inline'`
is required by Tailwind's generated utility classes.

## 8. Verify

1. Open the public URL over HTTPS.
2. Confirm the hero badge shows `API Online · Model Ready` and mode `LIVE`.
3. Open Credit Assessment, submit the canonical sample, and verify a real
   calibrated probability (≈16.34%), `LOW_RISK`, and threshold `0.30` from the
   backend response.
4. Open Model Performance, Threshold Analysis, and Calibration; verify charts
   and tables load from static report assets.
5. Stop the BFF: the app must show `UNAVAILABLE`, block live submission, and
   never fabricate a prediction.
6. Check browser console has no errors and no horizontal overflow at 360px.

## 9. Troubleshooting

- **Blank page:** wrong base path; check `dist/index.html` asset URLs.
- **Assets 404:** uploaded `dist/` as a nested folder; upload its *contents*.
- **Reports 404:** `VITE_BASE_PATH` incorrect or report files not uploaded.
- **CORS errors:** set BFF `ALLOWED_ORIGINS` to the exact site origin.
- **Always UNAVAILABLE:** `VITE_API_BASE_URL` unset/wrong, BFF down, or FastAPI
  model artifact missing.
- **Charts do not render:** ensure `plotly.min-*.js` chunk is uploaded; it is
  lazy-loaded on first chart and is not part of the initial bundle.
