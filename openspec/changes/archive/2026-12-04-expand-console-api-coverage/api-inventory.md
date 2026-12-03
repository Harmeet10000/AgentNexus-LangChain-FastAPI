# Registered API coverage baseline

HY4 Flash's static inventory was cross-checked against FastAPI's composed route table without entering lifespan. The current manifest contains 182 method registrations. With both console flags enabled, the composed table has the same 182 `(method, route template, handler)` identities; with both console flags disabled, the three conditional console mount registrations are absent and the remaining 179 identities still match. The earlier 176-registration baseline predates the owner-authorized evidence and finalized-report reads, each registered as a v1 compatibility alias and a v2 canonical route (four registrations total). A method list in one row represents separate registrations. Handler names distinguish repeated method/path registrations. The implementation gate compares the richer route identity and checks canonical targets end to end. This inventory captures application API routes and their dispositions. The separate MCP ASGI application remains a machine-client surface outside this HTTP application route table.

### Restricted invoice credit operator workflow

The selected operation is invoice credit application for a live platform
administrator using the existing `UserRole.ADMIN` authority used by credit
grants. This is the current global administration scope; invoices have no
tenant key, so no tenant membership is inferred or accepted in the request. The
operator request identifies only an invoice. The server resolves its owner
under the invoice lock and applies credits through the existing owner-scoped
transaction, with separate operator attribution in the audit record. The
existing `/api/v2/credits/apply-to-invoice` remains a verified-user owner
command. The Razorpay webhook remains a provider callback with no browser
workflow.

## Compatibility and collisions

- Each of the 63 entries under `/api/v1` is the same registered handler and method as its `/api/v2` counterpart. Its canonical target has the identical suffix. On the v2 table, `unified_rag` is the counterpart for the v1 RAG action. Existing WebSocket clients have a distinct compatibility disposition.
- The earlier `POST /api/v2/search/rag` collision is resolved: the composed table has one `unified_rag` registration at that path, and the separate Search RAG capability is registered at `/api/v2/search/index/rag`. The manifest and current route table contain no duplicate method/path registrations. The coverage gate still checks route identity and canonical target behavior so the collision cannot silently return.
- `POST /api/v2/credits/apply-to-invoice` remains the verified-user internal owner command. `POST /api/v2/admin/billing/credits/apply-to-invoice` is its restricted platform-admin browser operation; these distinct handlers must retain distinct registration identities and authorization dependencies. Administrative replay and dunning keep their existing application workflows.
- The `AGENT_CONSOLE_ENABLED` and `RETRIEVAL_FEEDBACK_CONSOLE_ENABLED` flags affect admission, documentation, and mounting differently. Inventory registered routes regardless of schema visibility, then test off, agent-only, feedback-only, and combined route behavior with a real build. Treat health routes as infrastructure and use application responses to present actionable availability.
- Source composition is in `apps/api/src/app/main.py`, `app/api/v1/__init__.py`, `app/api/v2/__init__.py`, and `app/platform/http/console_static.py` under `apps/api/src`. MCP uses a separate app in `app/mcp/server/http.py`.

## App

| Method | Route | Handler | Disposition |
|---|---|---|---|
| GET, HEAD | `/swagger.json` | `openapi` | Tooling · API schema |
| GET, HEAD | `/api-docs` | `swagger_ui_html` | Tooling · API docs |
| GET, HEAD | `/docs/oauth2-redirect` | `swagger_ui_redirect` | Tooling · API docs OAuth redirect |
| GET, HEAD | `/api-redoc` | `redoc_html` | Tooling · API docs |
| GET | `/health` | `get_deep_health` | Infrastructure · dependency health |
| GET | `/` | `root` | Infrastructure · service metadata |
| GET | `/metrics` | `metrics` | Infrastructure · metrics collector |
| GET | `/api/v2/health/live` | `get_self` | Infrastructure · liveness |
| GET | `/api/v2/health/self` | `get_self` | Alias · GET /api/v2/health/live |
| GET | `/api/v2/health/ready` | `get_health` | Infrastructure · readiness |
| GET | `/api/v2/health/` | `get_health` | Alias · GET /api/v2/health/ready |
| DELETE, GET, PATCH, POST, PUT | `/{path_name:path}` | `catch_all` | Infrastructure · fallback dispatcher |
| GET | `/console` | `console_root` | Mount · console redirect when bundle and flags allow |
| GET, HEAD | `/console/{asset_path:path}` | `console_file` | Mount · console SPA or asset when bundle and flags allow |

## Account

| Method | Route | Handler | Disposition |
|---|---|---|---|
| GET | `/api/v2/auth/tenants` | `list_tenant_choices` | Browser · existing |
| POST | `/api/v2/auth/register` | `register` | Browser · implemented |
| POST | `/api/v2/auth/login` | `login` | Browser · implemented |
| POST | `/api/v2/auth/logout` | `logout` | Browser · implemented |
| POST | `/api/v2/auth/refresh` | `refresh_token` | Browser · implemented |
| POST | `/api/v2/auth/verify-email` | `verify_email` | Browser · implemented |
| POST | `/api/v2/auth/resend-verification` | `resend_verification` | Browser · implemented |
| POST | `/api/v2/auth/forgot-password` | `forgot_password` | Browser · implemented |
| POST | `/api/v2/auth/reset-password` | `reset_password` | Browser · implemented |
| GET | `/api/v2/auth/oauth/{provider}/authorize` | `oauth_authorize` | Handoff · OAuth sign-in |
| GET | `/api/v2/auth/oauth/{provider}/link/authorize` | `oauth_link_authorize` | Handoff · OAuth account linking |
| GET | `/api/v2/auth/oauth/{provider}/callback` | `oauth_callback` | Handoff · OAuth provider redirect |
| GET | `/api/v2/auth/oauth/link/{action_token}` | `oauth_link_preview` | Browser · implemented |
| POST | `/api/v2/auth/oauth/link/{action_token}/confirm` | `oauth_link_confirm` | Browser · implemented |
| DELETE | `/api/v2/auth/oauth/{provider}/link` | `oauth_unlink` | Browser · implemented |
| GET | `/api/v2/auth/me` | `get_me` | Browser · implemented |
| GET | `/api/v2/auth/sessions` | `list_sessions` | Browser · implemented |
| DELETE | `/api/v2/auth/sessions/{session_id}` | `revoke_session` | Browser · implemented |
| DELETE | `/api/v2/auth/sessions` | `revoke_all_sessions` | Browser · implemented |
| GET | `/api/v2/profile/` | `get_profile` | Browser · implemented |
| PATCH | `/api/v2/profile/` | `update_profile` | Browser · implemented |
| POST | `/api/v2/profile/change-password` | `change_password` | Browser · implemented |
| POST | `/api/v2/profile/avatar` | `upload_avatar` | Browser · implemented |

## Administration

| Method | Route | Handler | Disposition |
|---|---|---|---|
| PATCH | `/api/v2/tenants/{tenant_id}/members/{user_id}/legal-roles` | `update_tenant_member_roles` | Browser · implemented |
| PATCH | `/api/v2/tenants/{tenant_id}/settings/self-review` | `update_tenant_self_review` | Browser · implemented |
| GET | `/api/v2/users/` | `list_users` | Browser · implemented |
| GET | `/api/v2/users/{user_id}` | `get_user` | Browser · implemented |
| PATCH | `/api/v2/users/{user_id}/role` | `update_user_role` | Browser · implemented |
| PATCH | `/api/v2/users/{user_id}/activate` | `activate_user` | Browser · implemented |
| PATCH | `/api/v2/users/{user_id}/deactivate` | `deactivate_user` | Browser · implemented |
| DELETE | `/api/v2/users/{user_id}` | `delete_user` | Browser · implemented |
| POST | `/api/v2/users/{user_id}/impersonate` | `impersonate_user` | Handoff · authorized, ephemeral token issuance |
| POST | `/api/v2/plans` | `create_plan` | Browser · implemented |
| PATCH | `/api/v2/plans/{plan_id}` | `update_plan` | Browser · implemented |
| POST | `/api/v2/plans/{plan_id}/archive` | `archive_plan` | Browser · implemented |
| POST | `/api/v2/payments/{payment_id}/refund` | `refund_payment` | Browser · implemented |
| POST | `/api/v2/invoices/{invoice_id}/void` | `void_invoice` | Browser · implemented |
| POST | `/api/v2/admin/billing/webhooks/{event_id}/replay` | `replay_webhook` | Browser · implemented |
| GET | `/api/v2/admin/billing/dunning` | `get_dunning_config` | Browser · implemented |
| POST | `/api/v2/admin/billing/dunning/run` | `run_dunning_now` | Browser · implemented |
| POST | `/api/v2/credits` | `grant_credit` | Browser · implemented |
| GET | `/api/v2/credits/balance/{user_id}` | `get_credit_balance` | Browser · implemented |
| GET | `/api/v2/credits/history/{user_id}` | `get_credit_history` | Browser · implemented |

## Documents

| Method | Route | Handler | Disposition |
|---|---|---|---|
| POST | `/api/v2/documents/upload` | `upload_document` | Browser · implemented |
| GET | `/api/v2/documents/{doc_id}/status` | `get_document_status` | Browser · existing |
| DELETE | `/api/v2/documents/{doc_id}` | `delete_document` | Browser · implemented |
| GET | `/api/v2/documents/{doc_id}/deletion-status` | `get_document_deletion_status` | Browser · implemented |
| POST | `/api/v2/documents/{doc_id}/recover` | `recover_document` | Browser · implemented |

## Search

| Method | Route | Handler | Disposition |
|---|---|---|---|
| POST | `/api/v2/search` | `unified_search` | Browser · existing |
| POST | `/api/v2/search/rag` | `unified_rag` | Browser · implemented |
| POST | `/api/v2/search/ask` | `ask_corpus` | Browser · implemented |
| POST | `/api/v2/legal/ask` | `ask_legal` | Browser · implemented |
| POST | `/api/v2/search/feedback` | `capture_retrieval_feedback` | Browser · existing |
| POST | `/api/v2/search/feedback/review` | `review_retrieval_feedback` | Browser · existing |
| GET | `/api/v2/search/feedback/queue` | `list_retrieval_feedback_queue` | Browser · existing |
| POST | `/api/v2/search/ingest` | `ingest_document` | Browser · implemented |
| GET | `/api/v2/search/ingest/{task_id}` | `get_ingest_status` | Browser · implemented |
| POST | `/api/v2/search/hybrid` | `hybrid_search` | Browser · implemented |
| POST | `/api/v2/search/index/rag` | `rag_search` | Browser · index context |

## Crawler

| Method | Route | Handler | Disposition |
|---|---|---|---|
| POST | `/api/v2/crawler/crawl` | `crawl_url` | Browser · implemented |
| GET | `/api/v2/crawler/crawl/{crawl_id}` | `crawl_status` | Browser · implemented |
| GET | `/api/v2/crawler/crawl/{crawl_id}/pages` | `crawl_pages` | Browser · implemented |
| GET | `/api/v2/crawler/crawl/{crawl_id}/chunks` | `crawl_chunks` | Browser · implemented |
| GET | `/api/v2/crawler/crawl/{crawl_id}/chunks/search` | `crawl_search_chunks` | Browser · implemented |
| POST | `/api/v2/crawler/crawl/{crawl_id}/cancel` | `cancel_crawl` | Browser · implemented |
| GET | `/api/v2/crawler/search` | `search_web` | Browser · implemented |
| GET | `/api/v2/crawler/rate-limit` | `get_rate_limit_info` | Browser · implemented |

## Agent Saul

| Method | Route | Handler | Disposition |
|---|---|---|---|
| POST | `/api/v2/agent-saul/sessions` | `create_session` | Browser · existing |
| GET | `/api/v2/agent-saul/sessions` | `list_agent_sessions` | Browser · existing |
| GET | `/api/v2/agent-saul/sessions/{session_id}/export` | `export_session_transcript` | Handoff · authorized NDJSON download |
| GET | `/api/v2/agent-saul/sessions/{session_id}/transcript` | `read_session_transcript` | Browser · existing |
| GET | `/api/v2/agent-saul/sessions/{session_id}/evidence/{evidence_id}` | `read_session_evidence` | Browser · owner-authorized bounded evidence excerpt |
| WS | `/api/v2/agent-saul/ws/{thread_id}` | `saul_ws_endpoint` | Compatibility · existing WebSocket clients |
| GET | `/api/v2/agent-saul/agui/bootstrap` | `console_bootstrap` | Browser · existing |
| POST | `/api/v2/agent-saul/agui/runs` | `run_agent` | Browser · existing |

| GET | `/api/v2/agent-saul/agui/sessions/{thread_id}/interrupts` | `read_console_interrupts` | Browser · restore paused decisions |

## Billing

| Method | Route | Handler | Disposition |
|---|---|---|---|
| GET | `/api/v2/plans` | `list_plans` | Browser · implemented |
| GET | `/api/v2/plans/{plan_id}` | `get_plan` | Browser · implemented |
| POST | `/api/v2/subscriptions` | `create_subscription` | Browser · implemented |
| GET | `/api/v2/subscriptions` | `list_subscriptions` | Browser · implemented |
| GET | `/api/v2/subscriptions/{subscription_id}` | `get_subscription` | Browser · implemented |
| POST | `/api/v2/subscriptions/{subscription_id}/cancel` | `cancel_subscription` | Browser · implemented |
| POST | `/api/v2/subscriptions/{subscription_id}/pause` | `pause_subscription` | Browser · implemented |
| POST | `/api/v2/subscriptions/{subscription_id}/resume` | `resume_subscription` | Browser · implemented |
| POST | `/api/v2/subscriptions/{subscription_id}/change-plan` | `change_plan` | Browser · implemented |
| GET | `/api/v2/subscriptions/{subscription_id}/change-preview` | `change_preview` | Browser · implemented |
| POST | `/api/v2/subscriptions/{subscription_id}/trial-extension` | `request_trial_extension` | Browser · implemented |
| GET | `/api/v2/subscriptions/{subscription_id}/payments` | `list_payments` | Browser · implemented |
| GET | `/api/v2/payments/{payment_id}` | `get_payment` | Browser · implemented |
| GET | `/api/v2/invoices` | `list_invoices` | Browser · implemented |
| GET | `/api/v2/invoices/{invoice_id}` | `get_invoice` | Browser · implemented |
| POST | `/api/v2/webhooks/razorpay` | `razorpay_webhook` | Service · Razorpay callback |
| POST | `/api/v2/credits/apply-to-invoice` | `apply_credit_to_invoice` | Service · internal owner-scoped invoice credit command |
| GET | `/api/v2/admin/billing/credits/invoices/{invoice_id}` | `get_admin_credit_invoice_target` | Browser · platform-admin narrow invoice selection summary |
| POST | `/api/v2/admin/billing/credits/apply-to-invoice` | `admin_apply_credit_to_invoice` | Browser · platform administrator, invoice owner resolved under lock |
