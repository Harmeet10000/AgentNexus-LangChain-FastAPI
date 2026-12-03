# console-route-navigation Specification

## Purpose
Defines the browser-visible route and navigation contract for the same-origin console so users can open, reload, and move between supported workspace and account destinations safely.
## Requirements
### Requirement: CRN-01 Supported console destinations remain addressable

The console SHALL resolve each supported destination from its URL on direct entry and reload, and SHALL display an unavailable view for an unrecognized destination. The supported route map is:

| URL | Destination | URL state |
|---|---|---|
| `/console/` | Workspace overview | none |
| `/console/account` | Account and session controls | optional validated `returnTo` destination |
| `/console/administration` | Authorized administration | none |
| `/console/auth` | Legacy account handoff alias | same account behavior as `/console/account` |
| `/console/auth/{unrecognizedPath...}` | Legacy auth fallback | account view; no inferred credential input |
| `/console/documents` | Documents | none |
| `/console/documents/{documentId}` | Document detail | one opaque document ID |
| `/console/search` | Search | none |
| `/console/retrieval-feedback` | Retrieval feedback | independently gated capability |
| `/console/agent-saul` | Agent Saul workspace | none |
| `/console/agent-saul/{sessionId}` | Agent Saul session | one opaque session ID |
| `/console/crawler` | Crawler | none |
| `/console/crawler/{crawlId}` | Crawler job | one opaque crawl ID |
| `/console/billing` | Billing | none |
| `/console/billing/{subscriptionId}` | Billing detail | one opaque subscription ID |
| `/console/auth/callback` | OAuth callback handoff | callback fragment is scrubbed after handling |
| `/console/auth/error` | OAuth error handoff | no credential parameters |
| `/console/auth/link/confirm` | OAuth link confirmation | `action_token` fragment only |
| `/console/verify-email` | Email verification handoff | `token` query parameter |
| `/console/reset-password` | Password reset handoff | `token` query parameter |

Each detail destination SHALL accept exactly one path segment, decode it once, and reject malformed escapes, empty values, dot segments, or values outside the currently accepted opaque identifier character set. A trailing slash on supported non-root paths SHALL resolve consistently with the current console's trailing-slash handling. `/console` SHALL continue to canonicalize to `/console/` through the server mount.

The route map SHALL remain in parity with the reviewed `expand-console-api-coverage` console route inventory. The `console-api-workspace` and `agent-console-frontend` requirements own feature workflow, API, and capability behavior; this capability owns route matching, URL validation, browser history, focus, and route composition. `/console/auth` and unrecognized `/console/auth/*` paths SHALL render the account handoff without silently rewriting the visible legacy URL or replacing its history entry. Known OAuth and one-time-token handoff paths retain their designated URL inputs.

#### Scenario: CRN-01.S1 Direct visit to a supported detail destination
- **WHEN** a user opens or reloads a supported detail URL
- **THEN** the console renders the corresponding feature with the decoded detail identifier and retains that URL

#### Scenario: CRN-01.S2 Invalid or unknown destination
- **WHEN** a user opens an unknown route, malformed encoded identifier, or detail path with extra segments
- **THEN** the console renders an unavailable destination and does not reinterpret the malformed path as a valid detail

### Requirement: CRN-02 Navigation preserves browser and assistive behavior

The console SHALL use same-origin links for internal navigation, preserve normal modified-click and new-tab behavior, update the address for supported navigation, and honor browser back and forward history. On a route change, the destination content SHALL be perceivable and keyboard focus SHALL move to the workspace content target without unexpected focus movement during in-place feature updates.

#### Scenario: CRN-02.S1 In-app navigation and browser history
- **WHEN** a user follows an internal route link and then uses browser back or forward
- **THEN** the address and rendered destination stay synchronized with each history entry

#### Scenario: CRN-02.S2 Modified or external link activation
- **WHEN** a user uses a modified click, a download link, a non-self target, or an external link
- **THEN** the browser's native link behavior is preserved

#### Scenario: CRN-02.S3 Route change focus
- **WHEN** client-side navigation or browser history displays a different workspace route
- **THEN** focus reaches the workspace content target after the destination is rendered

#### Scenario: CRN-02.S4 Scroll and history restoration
- **WHEN** a user navigates to a new route and then uses browser back or forward
- **THEN** a new route starts at the top, while a saved per-entry scroll position is restored on history traversal without changing the URL/destination pairing

#### Scenario: CRN-02.S5 Mobile navigation Sheet focus
- **WHEN** a user selects a workspace route from the open mobile navigation Sheet
- **THEN** the Sheet closes and route-content focus wins over Radix trigger-focus restoration; when the Sheet is dismissed without navigation, focus returns to its trigger

### Requirement: CRN-03 Authentication and authorization remain server-authoritative

The console SHALL resolve its current session through the existing same-origin cookie session flow before rendering protected workspace content. An unauthenticated visit to a protected route SHALL reach the account handoff with a validated return destination and return to that destination only after confirming the server session. The console SHALL distinguish unauthenticated, restricted, unavailable, and authenticated states, and SHALL NOT treat route metadata or client-side role checks as authorization to perform an operation.

#### Scenario: CRN-03.S1 Anonymous user opens a protected detail URL
- **WHEN** an unauthenticated user opens a supported protected URL
- **THEN** the account handoff receives the supported destination as a validated return target without accepting an external or unsupported URL

#### Scenario: CRN-03.S2 Anonymous user completes sign-in from a protected detail URL
- **WHEN** the user completes sign-in from an account handoff carrying a validated protected detail target
- **THEN** the console confirms the resulting server session and returns to that supported destination, including its valid detail identifier

#### Scenario: CRN-03.S3 Server denies access or session resolution is unavailable
- **WHEN** the server reports forbidden access or session resolution fails for a non-authentication reason
- **THEN** the console presents the restricted or unavailable state without redirect loops or protected feature content

#### Scenario: CRN-03.S4 Client route grants no authority
- **WHEN** a user reaches a route whose operation is not authorized by the server
- **THEN** the operation remains denied regardless of route visibility, cached client identity, or route context

#### Scenario: CRN-03.S5 Session changes during route preload or navigation
- **WHEN** sign-out, identity-epoch change, cross-tab session notification, or session revalidation occurs while a route is being preloaded or resolved
- **THEN** stale route work is cancelled or ignored, protected reads do not run before the shared session guard succeeds, and no identity or feature data from the prior session is reused

### Requirement: CRN-04 Account and OAuth handoffs preserve safe URL semantics

The console SHALL retain the existing account handoffs for OAuth callback, OAuth error, linked-account confirmation, email verification, and password reset. OAuth callback handling SHALL ignore bearer-like refresh-token values in the URL, scrub credential-like URL parameters from ordinary workspace routes before they remain in browser history, and preserve one-time form inputs only on their designated handoff routes. Link confirmation tokens SHALL be accepted only from the URL fragment.

#### Scenario: CRN-04.S1 OAuth callback with provider tokens in the URL
- **WHEN** the OAuth callback destination contains a refresh token in its query or fragment
- **THEN** the callback handoff does not consume that value and the visible URL is cleaned before normal console interaction

#### Scenario: CRN-04.S2 Credential-like parameters on a workspace route
- **WHEN** a non-handoff workspace URL contains a token, authorization, credential, password, secret, or code parameter
- **THEN** those sensitive parameters are removed from the visible URL using history replacement before normal workspace interaction continues

#### Scenario: CRN-04.S3 One-time account form input
- **WHEN** the user opens reset-password or verify-email with its token query parameter, or OAuth link confirmation with its action token fragment
- **THEN** the corresponding account handoff receives the designated input while unrelated callback credentials are not accepted

### Requirement: CRN-05 Deployment capabilities constrain console routes

The console SHALL respect the deployment's workspace and retrieval-feedback capability configuration. A disabled feature SHALL render as unavailable when its shell is mounted, and the server's existing static mount SHALL continue to determine which console surfaces can be loaded in workspace-enabled and feedback-only deployments.

#### Scenario: CRN-05.S1 Workspace capability is disabled
- **WHEN** a user directly opens a workspace route in a feedback-only deployment
- **THEN** the route does not expose workspace feature content while permitted account handoffs, static assets, and retrieval feedback remain available according to server configuration

#### Scenario: CRN-05.S2 Retrieval feedback capability is disabled
- **WHEN** a user directly opens the retrieval-feedback route while that capability is disabled
- **THEN** the route is unavailable and does not expose retrieval-feedback content

#### Scenario: CRN-05.S3 CSP and direct production load
- **WHEN** a supported route is loaded from the production same-origin mount
- **THEN** route rendering and assets work under the existing restrictive CSP and cache behavior

### Requirement: CRN-06 Route changes retain existing feature state ownership

Changing routes SHALL NOT create a second owner for authentication, tenant identity, or Agent Saul run state. Agent Saul run, resume, cancellation, interrupt, and identity-epoch behavior SHALL remain bound to the existing run provider and same-origin FastAPI request path; route unmount or identity change SHALL retain the current abort and transient-state cleanup guarantees.

#### Scenario: CRN-06.S1 Agent Saul route transition with an active run
- **WHEN** navigation or identity change unmounts the Agent Saul workspace during an active run
- **THEN** the existing run owner aborts or clears transient state according to its current lifecycle and no competing route-level run state is created

#### Scenario: CRN-06.S2 Route context and tenant selection
- **WHEN** a workspace feature requires a selected tenant or capability
- **THEN** the current tenant identity provider and server-derived capability rules remain authoritative for rendering and requests
