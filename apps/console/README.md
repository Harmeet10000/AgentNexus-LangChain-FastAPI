# Console development

Run FastAPI and Vite in separate terminals. This keeps the browser on Vite
while every relative `/api` request reaches the existing FastAPI API through
the Vite proxy.

Terminal 1, from the repository root:

```bash
AGENT_CONSOLE_ENABLED=true BACKEND_HOST=127.0.0.1 BACKEND_PORT=5000 make backend
```

Terminal 2:

```bash
cd apps/console
bun --bun vite --host 127.0.0.1 --port 5173 --strictPort
```

Open <http://127.0.0.1:5173/console/>. Keep the host and port fixed: Vite is
loopback-only and `--strictPort` fails instead of silently selecting a
different browser origin. The existing `/console/` Vite base supports direct
SPA links and HMR. Relative `/api` requests are forwarded to FastAPI without
rewriting `Host`, the path, cookies, or the `X-Agent-Console` marker. Agent Saul
event streams pass through this proxy. Both ordinary API calls and Agent Saul
run/resume requests use same-origin cookies, strip `Authorization` and any
caller-supplied tenant header, and attach the tenant header only from the
active server-authorized tenant context.

The feature flag exposes the console API and enables FastAPI's static mount for
final acceptance. The development page itself still comes from Vite. For
production, build with `bun run build` and let FastAPI serve the generated
`dist/` at `/console/` when `AGENT_CONSOLE_ENABLED` is enabled. Production uses
FastAPI's same-origin CSP, HTML revalidation, and immutable cache headers for
hashed assets; it does not run Vite or include the HMR client.
