# Expand the console to cover the backend API

**Class** L

## Why

The console supports Agent Saul and retrieval feedback, while people still need separate tools for account, document, search, crawler, and billing workflows. A single workspace should make those capabilities discoverable and reflect the outcomes the backend can actually confirm.

## What Changes

- Grow the existing `/console` into a role-aware workspace with Account, Documents, Agent Saul, Search, Crawler, Billing, and authorized Administration routes.
- Track every registered API operation against its browser workflow, browser protocol handoff, canonical equivalent, or service caller.
- Bootstrap the UI from the local React production template and use shadcn components. Use explicit state transitions and typed outcomes. Use Effect TS for workflows that need coordinated cancellation, scheduling, or resource cleanup.
- Preserve the same-origin Agent Saul stream and make OCR remediation link into the document workspace with a safe handoff.

## Capabilities

### New Capabilities

- `console-api-workspace` — API coverage, domain workflows, access, and state guarantees.

### Modified Capabilities

- `agent-console-frontend` — define the OCR handoff, authoritative preflight scope, and paused-session restoration.

## Impact

- `apps/console` routing, clients, components, build, and tests.
- FastAPI v2 composition and mounted surfaces provide the inventory. Backend authorization, service caller protocols, and hosted checkout remain authoritative.
- Existing SSE, crawler polling, OAuth redirects, email-token flows, and external checkout require explicit lifecycle handling.
