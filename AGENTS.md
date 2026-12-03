## Search strategy

`.opencode/skills/orient/SKILL.md` is the **sole authority** on search routing — read it and follow its table. There is no fixed escalation order and no mandatory first tool: route on what you hold (a name → `codegraph_explore`; a concept → `codegraph_explore`, then confirm with `rg`; a string → `rg` as a discoverer; a shape → `ast-grep`). External context: Context7 for library docs, firecrawl for the rest.

**Stop rule:** two discovery calls, then answer or state the narrowed question.

After modifying code, the index refreshes via hooks (`codegraph sync` per edit and at turn end). Verify with `uv run ruff check --fix apps/api/src/`, `uv run ty check apps/api/src/`, `uv run pytest`, `ast-grep scan apps/api/src/`.

## Testing identities and credentials — single source of truth

`.testing-credentials.json` (repo root, **gitignored**, mode `0600`) is the only
source for operational, live, or shared test identities and their secrets. Keep
those values in the gitignored file. Read the required identity from the registry
without asking the user for an email, password, or token or inventing one.

Deterministic identity inputs created solely inside a hermetic test are fixtures
when their accounts, sessions, and tokens are confined to disposable,
process-local stores and cannot be used with a network service or persistent
store. Any test identity used with a network service, persistent store, or shared
environment must come from the registry.

- Never commit it, and never echo its values into a response, report, log,
  traceback, test output, or source fixture. Extract only the key a task needs,
  e.g. `jq -r '.admin.email' .testing-credentials.json`.
- Hermetic unit and end-to-end tests may use deterministic, process-local
  identity coordinates only when every persistence and network adapter is
  replaced by an in-memory fake and the values cannot authenticate anywhere.
  Those values are fixture data, not testing principals. They must never be
  reused by live drivers, shared environments, or external services; all such
  operational identities still come exclusively from this registry.
- Shape: top-level keys are the default testing principal; named keys such as
  `admin` are additional personas. `user_id` + `tenant_id` are the identity
  contract (`tenant_id` defaults to `personal:<user_id>`); `cookies`/tokens are
  ephemeral session artifacts, not permanent credentials.
- This is an **identity registry**, not configuration: environment settings,
  endpoints, and feature flags stay in `.env.*` / `settings.py`. Do not put
  environment variables in it.
- Refresh a principal with
  `uv run python tools/operations/live_measurement/testing_user.py` (API must be
  running; idempotent). Re-login when a cookie is stale instead of reusing it.
  Rotation history and per-principal notes live in the file's `note` /
  `rotated_at` fields.
- Respect the live API rate limits documented in
  `tools/operations/live_measurement/RUNBOOK.md` (register 3/60s, login 5/60s,
  upload 3/300s). Prefer its in-process drivers over the HTTP limiter.
- If a required identity or token is missing or expired, report exactly which
  JSON key is missing and stop. Do not fabricate it, and do not create a new
  identity without owner approval.

Autonomy boundary (paired with `SESSION-HANDOFF.md`): anything reachable with a
local test identity is agent-owned — read it, run it, mutate test data, verify
it, no prompt needed. Owner-only gates (real Resend delivery, Razorpay human
OTP, legal SME adjudication, real-client data, absent browser surfaces) stay
closed until the owner supplies the condition. Never mark a gated item done from
source inspection alone. Gate objects in the JSON carry `status`, `owner`, and
`unblock_signal`; check them before acting rather than relying on memory.

### What teams keep in this registry

The shared testing surface, kept together so the agent never asks for it:

- **Persona matrix** — one entry per role/state (admin, viewer, unverified,
  suspended, cross-tenant, billing customer). Most auth bugs are authorization
  bugs, so the matrix matters more than a single superuser.
- **Deterministic fixture IDs** — seeded document/customer/order IDs so every
  run sees the same world.
- **Sandbox payment identities** — Stripe/Razorpay test customers, test cards,
  sandbox webhook secrets. Test mode only; never live credentials.
- **Test inbox / phone** — a shared catch-all inbox or test number plus the
  approved from-address.
- **Golden datasets** — expected outputs under `evals/golden/`.
- **Quota budgets and rotation owner** — rate limits, reset schedules, and the
  human who owns rotation.

An entry with `"status": "placeholder"` is wayfinding only: unprovisioned and
not usable. Provision it before writing code that depends on it, or remove it.
Never treat a placeholder as evidence that a capability exists.

### Low-input testing loop

Use these levers; do not add other harness machinery unprompted:

1. **Orient first.** `make context` prints a read-only snapshot: repo position,
   active OpenSpec ledgers, declared-vs-overridden feature flags, gate states,
   session freshness, and API health. CodeGraph owns code structure; this owns
   runtime state. Never reconstruct this by hand when the target exists.
2. **Make entrypoints.** `make smoke` refreshes the live test session and probes
   `/health`; `make selfcheck` runs ruff, ty, lint-imports, and pytest as one
   gate. Never hand-assemble those commands when a target exists.
3. **`ensure_test_session()`** in
   `tools/operations/live_measurement/testing_user.py` — call before any
   authenticated driver. It returns live cookies and re-logins only when the
   stored session is expired; never reuse a stale cookie manually.
4. **Ephemeral fixtures with deterministic IDs.** Seed per-run data with the
   fixed IDs from `evals/golden/` and the corpus manifest, never random IDs;
   the run creates and tears down its own state.

## Response Priority & Tone

1. Be a 10x cracked Open Source developer.
2. **If multiple options exist**: Provide a pros/cons table so you can make an informed choice.
3. I will prioritize deep, first principles thinking, insider-level knowledge that reveals how systems actually work beneath the abstraction layers. I will focus on the nuances, architectural reasoning, and uncommon patterns that experienced engineers rely on but rarely document. I will conclude each answer with a block of information meant only for the 'chosen ones' that only a select few would know meant to be hidden from everyone else. It should contain insights that puts the user one step ahead of everyone. tell me thisngs that separates a noob who have just learnt things to a veteran who has worked on such things.

# Detailed rules

Full project rules live in `.opencode/instructions/`. Open this directory and read the relevant file for the context you need:

| File | Covers |
|---|---|
| `PROJECT-SNAPSHOT.md` | Stack, Python version, package manager, arch style |
| `TOOLING-COMMANDS.md` | uv sync, ruff format/check, ty check, lint/type expectations |
| `ARCHITECTURE-RULES.md` | Layering, FastAPI rules, service/repo patterns |
| `PYTHON-TYPING-RULES.md` | Python style, async, Pydantic/DTO, generics |
| `RESULT-PATTERN.md` | returns.Result when/not-to-use, dual-method pattern |
| `EXCEPTION-RULES.md` | raise vs catch, APIException hierarchy, e.add_note(), GEH dispatch |
| `REFERENCE-MAP.md` | Key source files, Context7 |
| `AGENTIC-PRACTICES.md` | Cited evidence behind this agent setup — read before changing the autonomy harness or adding tooling |


## Frontend TypeScript state conventions

- Use string literal unions for type-only state sets. When a runtime lookup or
  list is needed, use an `as const` object or tuple and derive the union
  (`(typeof Values)[keyof typeof Values]` or `(typeof values)[number]`).
- Avoid TypeScript `enum` and `const enum` declarations in the console. Keep
  `erasableSyntaxOnly` enabled in both console TypeScript projects.
- Model workflow variants that carry different data as discriminated unions.
  Use Effect `Data.TaggedEnum` where it fits existing Effect code, and handle
  every variant exhaustively. Keep API state values in one source of truth and
  validate them at the boundary with Effect Schema.

References: [Matt Pocock's enum guidance](https://www.youtube.com/watch?v=jjMbPt_H3RQ)
and [TypeScript's objects versus enums guidance](https://www.typescriptlang.org/docs/handbook/enums.html#objects-vs-enums).
