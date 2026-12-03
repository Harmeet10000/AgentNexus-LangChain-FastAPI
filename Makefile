.PHONY: help backend check-imports lint format type-check precommit test test-e2e coverage context smoke perf-gate selfcheck migrate-create migrate-up migrate-down migrate-current migrate-history celery celery-ingestion celery-crawler celery-beat celery-command celery-completeness image-build image-build-prod image-push image-tag
.PHONY: console-install console-dev console-build console-check console-check-routes console-lint console-format-check console-format

help:
	@echo "Available commands:"
	@echo "  make backend        - Start the FastAPI backend (override BACKEND_HOST/BACKEND_PORT)"
	@echo "  make console-install      - Install pinned console dependencies and apply patches"
	@echo "  make console-dev          - Start Vite with hot reload on port 5173"
	@echo "  make console-build        - Generate the route tree and build console assets into dist/"
	@echo "  make console-check        - Verify route freshness and type-check app and tooling"
	@echo "  make console-check-routes - Check the generated TanStack route tree for drift"
	@echo "  make console-lint         - Run console ESLint with zero warnings allowed"
	@echo "  make console-format-check - Check console formatting"
	@echo "  make console-format       - Format console files in place"
	@echo "  make lint           - Run ruff linter with auto-fix"
	@echo "  make format         - Format code with ruff"
	@echo "  make type-check     - Run ty type checker"
	@echo "  make precommit      - Run pre-commit hooks on all files"
	@echo "  make test           - Run pytest with stop on first failure"
	@echo "  make test-e2e       - Run the hermetic end-to-end critical-journey suite"
	@echo "  make coverage       - Run pytest with the measured coverage regression gate"
	@echo "  make context        - Read-only snapshot: repo, OpenSpec, flags, gates, health"
	@echo "  make smoke          - Refresh the live test session and probe /health"
	@echo "  make selfcheck      - Full gate: ruff, ty, lint-imports, pytest"
	@echo "  make migrate-create - Create new migration (use MSG='message')"
	@echo "  make migrate-up     - Apply all migrations"
	@echo "  make migrate-down   - Rollback last migration"
	@echo "  make migrate-current- Show current migration"
	@echo "  make migrate-history- Show migration history"
	@echo "  make celery         - Start the default-queue Celery worker"
	@echo "  make celery-ingestion - Start the ingestion-queue Celery worker"
	@echo "  make celery-crawler - Start the crawler-queue Celery worker"
	@echo "  make celery-beat    - Start the Celery scheduler"
	@echo "  make celery-command - Print the worker and scheduler commands without running them"
	@echo "  make celery-completeness - Check aggregate catalog queue coverage"
	@echo "  make image-tag      - Print computed IMAGE_TAG (sha-<commit>[-dirty])"
	@echo "  make image-build    - Build dev image with git-sha labels (IMAGE_TAG=sha-xxx)"
	@echo "  make image-build-prod - Build prod image with git-sha labels"
	@echo "  make image-push     - Push prod image to GHCR (requires IMAGE_TAG)"

# Backend
BACKEND_HOST ?= 0.0.0.0
BACKEND_PORT ?= 5000
# Runtime processes execute through the venv entry points directly, NOT through
# `uv run`: uv interposes its own relay on the child's stdout/stderr, and when
# those fds are the journald socket of a systemd user unit the relayed output
# never arrives (F12c — zero application lines in the journals). Dev tooling
# below keeps `uv run` because a terminal target is unaffected.
BACKEND_CMD := .venv/bin/uvicorn app.main:app --host $(BACKEND_HOST) --port $(BACKEND_PORT)

backend:
	$(BACKEND_CMD)

# Frontend
CONSOLE_DIR := apps/console

console-install:
	cd $(CONSOLE_DIR) && bun install --frozen-lockfile

console-dev:
	cd $(CONSOLE_DIR) && bun run dev

console-build:
	cd $(CONSOLE_DIR) && bun run build

console-check:
	cd $(CONSOLE_DIR) && bun run check

console-check-routes:
	cd $(CONSOLE_DIR) && bun run check:routes

console-lint:
	cd $(CONSOLE_DIR) && bun run lint

console-format-check:
	cd $(CONSOLE_DIR) && bun run format:check

console-format:
	cd $(CONSOLE_DIR) && bun run format

# Code Quality
check-imports:
	uv run lint-imports

lint:
	uv run ruff check --fix .

format:
	uv run ruff format .

type-check:
	uv run ty check apps/api/src/

precommit:
	uv run pre-commit run --all-files

# Testing
test:
	uv run pytest -x

# End-to-end critical journeys. Hermetic by construction: the real ASGI app and
# its dependency graph run with narrow doubles at the Mongo/Redis/Postgres/mail
# edges, so no live service, secret or .env file is needed. Keep this target
# separate so the exact CI command stays explicit and runnable on its own.
test-e2e:
	uv run pytest tests/e2e/ -q -m e2e --tb=short

# Coverage regression gate. Scope and flags are shared with CI (test.yml); the
# recorded baseline and threshold rationale live in docs/coverage-gate.md.
coverage:
	uv run pytest tests/ -q --tb=short --cov=app --cov=database --cov-report=term-missing --cov-report=lcov --cov-report=html

# Read-only orientation. Complements CodeGraph: static code structure lives
# there; this prints the runtime/session state an index cannot see.
context:
	uv run python tools/operations/live_measurement/agent_context.py

# Live identity refresh + readiness probe. The API must already be running;
# testing_user.py is idempotent and reuses the stored password.
smoke:
	uv run python tools/operations/live_measurement/testing_user.py
	uv run python -c "import httpx,json; c=json.load(open('.testing-credentials.json')); r=httpx.get(c['base_url']+'/health',timeout=30.0); r.raise_for_status(); print('health',r.status_code)"

# RRF fusion regression gate. Baseline, method and budget rationale live in
# docs/code-maintainability/performance-baselines.md.
perf-gate:
	uv run pytest tests/performance/ -q

# One command for the full local gate; do not hand-assemble these flags.
selfcheck:
	uv run ruff check apps/api/src/ tests/
	uv run ty check apps/api/src/
	uv run lint-imports
	$(MAKE) perf-gate
	$(MAKE) coverage

# Database Migrations
migrate-create:
	uv run alembic -c apps/api/alembic.ini revision --autogenerate -m "$(MSG)"

migrate-up:
	uv run alembic -c apps/api/alembic.ini upgrade head

migrate-down:
	uv run alembic -c apps/api/alembic.ini downgrade -1

migrate-current:
	uv run alembic -c apps/api/alembic.ini current

migrate-history:
	uv run alembic -c apps/api/alembic.ini history --verbose

# Celery
#
# Worker startup goes through the installed role interface. The profile resolves
# queue, pool, concurrency and child recycling in one place; deployment files
# only select a role and may add harmless Celery flags such as log level.
# Same F12c rule as BACKEND_CMD: run the venv entry point directly — `uv run`
# interposes a relay that loses the child's stdout/stderr when the unit's fds
# point at the journald socket, which made workers and the API journal-blind.
CELERY_WORKER_CMD := .venv/bin/worker

# The three commands the deployment actually runs, all derived from the one
# interface. Two workers, not one:
# ingestion is minutes of model work per message and the default queue carries
# sub-second billing and transactional-email tasks, so one shared worker pool means
# those wait behind ingestion whenever every slot is busy. `worker_prefetch_multiplier=1`
# does not prevent that — prefetch stops a worker hoarding messages off the broker and
# says nothing about head-of-line blocking once every slot is occupied. Disjoint
# queues with disjoint consumers is what removes the coupling.
#
# The role interface emits exactly one queue selection. A worker started without
# one consumes every queue the application declares, including the dead-letter
# queue, and can re-run messages parked for inspection.
#
# The concurrency figures: the default queue's tasks are short and mostly waiting on
# other services, so it can afford slots; ingestion holds a document-conversion and
# embedding pipeline per slot, so two is deliberate rather than conservative — raising
# it multiplies peak memory by whatever the largest document costs.
CELERY_DEFAULT_WORKER_CMD := $(CELERY_WORKER_CMD) --role default --loglevel=info
CELERY_INGESTION_WORKER_CMD := $(CELERY_WORKER_CMD) --role ingestion --loglevel=info
CELERY_CRAWLER_WORKER_CMD := $(CELERY_WORKER_CMD) --role crawler --loglevel=info
CELERY_BEAT_CMD := .venv/bin/beat --loglevel=info
CELERY_COMPLETENESS_CMD := uv run worker-completeness --consumed-queue default --consumed-queue ingestion --consumed-queue crawler

celery:
	$(CELERY_DEFAULT_WORKER_CMD)

celery-ingestion:
	$(CELERY_INGESTION_WORKER_CMD)

celery-crawler:
	$(CELERY_CRAWLER_WORKER_CMD)

celery-beat:
	$(CELERY_BEAT_CMD)

# Prints the commands rather than running them, so a file that must document them can
# assert against these instead of holding a second copy.
celery-command:
	@echo '$(CELERY_DEFAULT_WORKER_CMD)'
	@echo '$(CELERY_INGESTION_WORKER_CMD)'
	@echo '$(CELERY_CRAWLER_WORKER_CMD)'
	@echo '$(CELERY_BEAT_CMD)'

celery-completeness:
	$(CELERY_COMPLETENESS_CMD)

# --- Docker image versioning (git-sha) ---------------------------------------
# ponytail: single source of truth for IMAGE_TAG — sha-<short> + -dirty if working tree is dirty.
# No new tooling: git + date + pyproject version. Upgrade to semantic-release when you need auto-bump.
REGISTRY ?= ghcr.io/harmeet10000/langchain-fastapi-production
GIT_SHA ?= $(shell git rev-parse --short HEAD 2>/dev/null || echo unknown)
GIT_DIRTY ?= $(shell git diff --quiet 2>/dev/null || echo -dirty)
BUILD_DATE ?= $(shell date -u +"%Y-%m-%dT%H:%M:%SZ")
APP_VERSION ?= $(shell grep -Po '(?<=^version = ")[^"]*' apps/api/pyproject.toml 2>/dev/null || echo 1.0.0)
IMAGE_TAG ?= sha-$(GIT_SHA)$(GIT_DIRTY)

image-tag:
	@echo '$(IMAGE_TAG)'

image-build:
	docker build \
		-f deploy/docker/dev.Dockerfile \
		--target dev \
		--build-arg GIT_SHA=$(GIT_SHA)$(GIT_DIRTY) \
		--build-arg BUILD_DATE=$(BUILD_DATE) \
		--build-arg APP_VERSION=$(APP_VERSION) \
		-t $(REGISTRY):$(IMAGE_TAG) \
		-t $(REGISTRY):dev \
		.

image-build-prod:
	docker build \
		-f deploy/docker/prod.Dockerfile \
		--target production \
		--build-arg GIT_SHA=$(GIT_SHA)$(GIT_DIRTY) \
		--build-arg BUILD_DATE=$(BUILD_DATE) \
		--build-arg APP_VERSION=$(APP_VERSION) \
		-t $(REGISTRY):$(IMAGE_TAG) \
		.

image-push:
	@test "$(IMAGE_TAG)" != "sha-unknown" || (echo "IMAGE_TAG is unknown — not pushing"; exit 1)
	docker push $(REGISTRY):$(IMAGE_TAG)
