# Console release

The production console is a static image built from `apps/console/Dockerfile`.
Its artifact and release cadence are independent of the FastAPI and Celery
image. The frontend build uses the pinned Bun toolchain and emits assets under
`/console/`.

## Build and publish

Run the console-only Cloud Build pipeline:

```bash
gcloud builds submit \
  --config=infra/gcp/cloudbuild-console.yaml \
  --region=us-central1
```

It publishes `langchain-fastapi-console:<SHORT_SHA>` to Artifact Registry. It
does not build, publish, or deploy the backend. Record the selected console tag
separately from the API `IMAGE_TAG`.

## Deploy or roll back

Set the immutable tags in the deployment environment and update Compose:

```bash
IMAGE_TAG=<api-release-tag> \
CONSOLE_IMAGE_REPOSITORY=<registry>/<project>/langchain-fastapi-console \
CONSOLE_IMAGE_TAG=<console-release-tag> \
docker compose -f docker-compose.prod.yml up -d console caddy
```

Change only `CONSOLE_IMAGE_TAG` to roll the UI forward or back. Caddy routes
`/console/` to the static service and keeps `/api/*` on FastAPI, so the UI uses
the API origin and its existing cookie plus Origin/CSRF checks. The optional
FastAPI static mount remains useful for local development when
`apps/console/dist/index.html` exists.

The console service reports readiness at `/health/ready`. The SPA document is
not cached, content-hashed assets are immutable, and extensionless routes fall
back to `index.html` while missing file-like paths stay 404.
