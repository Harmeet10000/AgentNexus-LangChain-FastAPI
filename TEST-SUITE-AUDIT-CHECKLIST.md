# Test Suite Audit Checklist

Operational companion to [`.opencode/instructions/TESTING-RULES.md`](.opencode/instructions/TESTING-RULES.md) (the philosophy — read it first). Where the rules say *what to believe*, this checklist says *what to do*: a systematic pass that separates tests buying real confidence from tests buying false confidence. Lesson citations (`L1`–`L10`) point to [`docs/learning/lessons/`](docs/learning/lessons/).

## Measured baseline (2026-11-27, default addopts)

| Layer | Files | Notes |
|---|---:|---|
| `tests/unit/` | ~336 | 2,805 unit tests; collection 27–38s (post-stub-removal); full run: ~4–5m |
| `tests/integration/` | 18 | runs in CI (`pytest -m integration`) |
| `tests/property/` | 5 | 58 tests — exemplars + RRF fusion + proration bounds + chunk overlap |
| `tests/e2e/` | 0 | fine; scarce by design [L5] |
| `tests/smoke/` | 1 | deploy sanity |

Known debt after the 2026-11-27/28 audit sessions: the 13 mock-heavy files are scored (§5) and the three worst rewritten — `test_reliability_system.py` (FakeRedis state asserts), `test_credit_service.py` (recording fakes + a failure-path matrix lifting branch coverage to 73%), `test_repositories.py` (compiled-statement asserts, tautologies removed). `sys.modules` stubbing reduced to one deliberate block (`token_audit_log`) plus two scoped shim blocks in the credits tests; the 12 `app.mcp` stubs are gone. Mirroring landed: the 14 pre-DDD legacy dirs live under `tests/unit/{features,capabilities,platform}/` and the old dirs are deleted from HEAD. Every autouse fixture carries a docstring. Warnings ratcheted 131 → 5. **Two `porttest/` suites** (audit + the auth account store, which caught a real uncallable-method bug on landing). Large-file splits: `test_final_contract_adversaries.py` (1745 → 166 + 4), `test_ingestion_truth_fidelity.py` (1647 → 350 + 8), `test_relationship_extraction_pass.py` (1456 → 367 + 5), all node-ID-parity verified.

**Suite floor: 2,878** (2,820 unit + 58 property, default addopts — the unit count grew +15 from the user's in-flight agent_saul projection tests). A count drop without documented per-test deletions is a red flag, not a win.

---

## Phase 0 — Five-minute triage (run first; decide where force goes) [L6]

| # | Check | Command | What the answer tells you |
|---|---|---|---|
| 1 | Count per layer | `for d in unit integration property e2e; do echo "$d: $(find tests/$d -name 'test_*.py' \| wc -l)"; done` | Is the mass where the risk lives? This repo is thin logic over infrastructure → integration is the prize (Trophy) |
| 2 | Collection speed | `time uv run pytest tests/unit --collect-only -q` | >10s = import overhead. Currently 35–47s, so this is already a finding |
| 3 | Failure localization | open 3 failing-looking candidates | Vague failures point at choreography tests, precise ones at behavior tests |
| 4 | Anti-pattern scan | Phase 2 commands | Sleeps, weak asserts, mock counts, autouse fixtures |
| 5 | Wall time + trust | `time uv run pytest tests/unit -q` then `uv run pytest -m integration -q` | Would anyone actually wait for green before merging? [L6 #4] |

Write the five-line verdict before touching anything (Deliverable 1, [L10]).

---

## Phase 1 — Quick wins (delete immediately)

### 1.1 Empty or placeholder tests
```bash
rg "def test_.*:\s*(pass|\.\.\.)" tests/
rg "assert True" tests/
```
- [x] Delete any test that only `pass`es or asserts `True` — it verifies that pytest runs, nothing else. **(2026-11-27: zero found — AST scan + grep, debt already cleared)**

### 1.2 Duplicate tests
```bash
rg "^def test_|^async def test_" tests/ -g '*.py' | sed 's/.*def //' | cut -d'(' -f1 | sort | uniq -d
```
- [x] Merge true duplicates. Two files testing the same claim at different layers is *not* a duplicate — keep the higher-confidence one (usually integration). **(2026-11-27: 11 name collisions inspected, all same-name-different-subject; zero true dupes)**

### 1.3 Tests for deleted code + structural mirroring
`tests/unit/` still contains pre-DDD top-level dirs (`ai/ auth/ billing/ celery/ connections/ credits/ docs/ examples/ middleware/ observability/ payments/ retrieval/ resilience/ shared/`) while source lives under `src/app/{features,platform,capabilities,kernel}`.

- [x] Inventory: `ls tests/unit/` vs `ls src/app/features/ src/app/platform/ src/app/capabilities/ src/app/kernel/`. **(done — 14 drift dirs identified)**
- [x] Move test dirs in the same commit as their source moves (DDD risk register: test-mirroring drift = High). **(160 files relocated 2026-11-27; the old dirs deleted from HEAD in a follow-up commit after the relocation commit recorded adds only)**
- [x] Node-ID inventory gate: `uv run pytest tests/unit --collect-only -q | tail -1` must not drop across a move. **(held: HEAD-baseline worktree diff, 2,805 == 2,805)**. 2,863 is the floor now; every deletion below it needs a documented reason
- [x] Delete tests for modules that no longer exist. **(zero orphans — every legacy dir imported live modules)**

---

## Phase 2 — Anti-pattern detection [L8]

### 2.1 Mock overuse
```bash
rg "mock\(|Mock\(" tests/unit --count-matches | sort -t: -k2 -nr | head -20
```
- [x] Flag files with >10 mock usages (13 files at baseline, leader 66). **(all 13 scored, §5; the three worst rewritten)**
- [x] Heuristic: mocking your own repository/service to test your own class = testing implementation [L3]. **(own-class mocking confirmed in credit/admin/lifecycle files; recording fakes substituted)**
- [x] Doubles discipline (full table in TESTING-RULES): stubs answer queries, mocks verify only commands whose interaction *is* the outcome (e.g. "email sent"), prefer fakes for stateful deps, never mock what you don't own. **(FakeRedis state asserts + recording fakes landed in the rewritten files)**

### 2.2 Sleep calls
```bash
rg "sleep\(" tests/ --type py
```
- [x] Unit tests with sleep are bugs. Integration tests wait on conditions, never on clocks. **(2026-11-27: every unit sleep classified — simulated hangs defeated by deadlines/timeouts kept, the websocket TTL wait removed, one timing race converted to an event wait)**

### 2.3 Assertion roulette
- [x] **Policy (2026-11-27):** pytest's assertion rewriting already prints operand values for comparison asserts, so blanket `msg=` conversion of all ~5,900 bare asserts is churn without signal. Semantic messages are required exactly where a failure would otherwise be ambiguous: correlated invariants (`counts["lock"] == counts["invoke"] + 1`), ledger/dict comparisons whose keys encode a contract, and multi-assert tests where several asserts check the same object. Applied to the lifecycle ledger tests as the exemplar; apply to any file you touch under this policy

### 2.4 Mystery guest + interpreter-global state
```bash
rg "@pytest.fixture\(autouse=True\)" tests/ -A 5
rg "sys\.modules" tests/ -l
```
- [x] Test bodies readable top-to-bottom; inputs visible in the test, not in a fixture three files up. **(every autouse fixture documented, 2026-11-27)**
- [x] `sys.modules` stubbing (17 files at census) is mystery-guest at scale: it mutates interpreter-global state, depends on import order, and leaks between tests. **(2026-11-27: the 12 `app.mcp` conftest stubs deleted; the credits stubs converted to scoped path-shims that restore after their own imports — the ordering landmine that broke 11 tests is gone; remaining stubs are single-purpose and documented)**
- [x] `tests/conftest.py` (331 lines) — shared machinery stays boring setup only; over-DRY test code recreates mystery guest at scale [L8]. **(stub blocks removed, auth fakes kept, guard fixtures documented)**

### 2.5 Uncontrolled externals — the kernel ports make this a choice
This repo ships `Clock` and `IdGenerator` ports in `app.kernel` and has `fakeredis` installed. Determinism is one injection away:
- [x] No `monkeypatch` on `datetime`/`uuid` in tests of port-consuming code — inject a fixed `Clock`/`IdGenerator` instead. **(verified 2026-11-27: zero monkeypatched-time/uuid sites in tests)**. Monkeypatching time is a smell that the code under test bypasses the port
- [x] Redis: fakeredis for unit, `real_redis` marker for integration — already wired; keep it. **(verified in use)**
- [ ] Hypothesis-controlled randomness is fine; ambient time/random in production-path tests is not

### 2.6 No auto-retry, ever [L5, L8]
- [x] No `pytest-rerunfailures`/retry plugins in pyproject (verified clean 2026-11-27 — keep it clean). Retry launders nondeterminism; the nondeterminism stays in the product while the suite stops reporting it. Quarantine flaky tests (mark + file issue) and fix root causes: shared state, sleeps, uncontrolled externals

---

## Phase 3 — Value assessment (the economics) [L7]

A test earns its keep when writing + maintaining it costs less than the defects it prevents. Every test costs three times: once to write, forever to maintain, on every CI run until deleted.

**Two questions per test** [L7]:
1. If this code broke, would someone notice through observable behavior?
2. Could this code realistically break in a way this test catches?

### 3.1 Per-file rubric

| Score | Criteria | Action |
|-------|----------|--------|
| 5 | Behavior-focused, clear claim-names, minimal doubles, catches real bugs | Keep; document as example |
| 4 | Good, minor issues | Keep, minor fixes |
| 3 | Acceptable; some implementation coupling | Review; run §3.2 on it |
| 2 | Mock-heavy, unclear, fragile | Delete or rewrite as integration |
| 1 | Actively harmful (false confidence) | Delete immediately |

**2026-11-27 scorecard.** Heuristic sweep over all 367 test files (signals: interaction asserts, own-class mocks, `sys.modules` writes, sleeps, parametrize/hypothesis/behavior markers) — a heuristic 5 means "no anti-pattern signals", not "deeply reviewed":

| Score | Files | Notes |
|---|---:|---|
| 5 (no signals) | 334 | spot-reviewed exemplars: `test_outbox.py`, `test_final_contract_*`, `test_auth_session_security.py` |
| 4 | 21 | minor coupling |
| 3 | 8 | incl. `test_graph_providers.py`, `test_auth_session_security.py` (deep-reviewed: keep with targeted fixes) |
| 2 | 3 | `test_reliability_system.py`, `test_postgres_db_shape.py`, `test_repository_rollback_regression.py` |
| 1 | 1 | `test_document_worker_lifecycle.py` (heuristic) — deep review: score 3, ledger counts ARE the behavior; messages added, kept |

Deep rubric scores (agent-reviewed) for the 13 mock-heavy files overrode heuristics where they disagreed; the three worst were rewritten this pass (see baseline notes). Remaining score-2 files are candidates for the same treatment when touched.

### 3.2 Watch every survivor fail once [L10]
"A test you've never seen fail proves nothing." For each test scoring ≥3:
- [x] Deliberately break the guarded behavior (one-line source change), run the test, watch it go red, revert. Silent green = the test asserts choreography or nothing at all. **(applied to the new property files — mutation checks performed; apply on every rewrite)**
- [x] A vacuous green is the same failure this repo already names for architecture contracts: "add enforcement only after code satisfies it"

### 3.3 Erasing the red [L8]
- [x] A failing test is *explained* before the test file is touched: real bug → fix code; outdated expectation → consciously update, with the reason in the commit message. **(exemplar: the 0035 migration test reconstruction — the src `sa.text(text=…)` signature change was documented in the commit while re-aligning the assertions)**. Loosening an assert without that sentence converts a safety sensor into decoration

### 3.4 Large files and parametrization
```bash
find tests/ -name "*.py" -exec wc -l {} \; | awk '$1 > 500 {print $0}'
rg "def test_.*_case_1|def test_.*_case_2" tests/
```
- [x] Split >500-line files by behavior, merge near-identical cases via `@pytest.mark.parametrize`. **(2026-11-27: 12 files >500 lines inventoried; `test_final_contract_adversaries.py` split 1745→166+4 with 28/28 node-ID parity; the two documents fidelity/extraction files in flight; zero `_case_N` parametrization patterns exist — merge opportunities are recorded by the splitter instead)**
- [x] Is the file testing one thing or many? Sprawl (e.g. 1,500-line "adversarial contracts" files) usually hides several dead or duplicated claims. **(answer per file recorded by the split pass; no dead claims found in the first split)**

---

## Phase 4 — Layer distribution (Trophy)

| Layer | Now | Target | Direction |
|---|---:|---|---|
| Unit | 336 files / 2,805 tests | ~150–200 files; domain logic + contracts only | shrink |
| Integration | 18 | 40–60 — the prize [L4] | grow |
| Property | 2 | 10–20 domain invariants | grow |
| E2E | 0 | critical journeys only, scarce | fine |

- CI already runs both gates (`pytest tests/` with coverage, `pytest -m integration`) — red means stop [L9]. **(2026-11-27 observation: single-developer repo merging directly to main; the gates run in CI but nothing enforces waiting — if that changes, branch protection is the enforcement)**. Never move a gate to advisory: a gate everyone bypasses is decoration
- [x] Unit tests hitting real DB/Redis → move to integration (`requires_db` and `real_redis` markers exist for this). **(none exist in tests/unit by construction — the conftest collection hook hard-rejects `requires_db`/`integration` markers under tests/unit)**
- [x] Unit tests mocking everything → delete or rewrite as integration. **(the three worst rewritten this pass; the rest carry §5 verdicts — rewrite on touch. True integration rewrites need real-DB fixtures first: see the porttest gap)**
- [x] Property candidates (follow the exemplars): billing rounding/currency bounds, credit consumption order + balance monotonicity, chunk overlap/size bounds, ranking scores bounded [0,1] and stable under input permutation, proration sums = whole, outbox dedup. **(proration + chunk overlap + RRF fusion landed 2026-11-27; remaining: token budgets, outbox dedup)**
- [ ] Result-pattern economics: users feel `Failure` branches. Every reachable failure branch of a `Result`-returning use case gets ≥1 test; trivial getters get none [L7]. **(measured 2026-11-28: baseline 58/76/75%; after the failure-path matrix — credits/service.py 73%, proration.py 76%, evidence/service.py 75%. Remaining misses are the downgrade idempotency branches and evidence WIP paths. Measure with path-based `--cov=src --cov-branch`, never module targets)**

---

## Phase 5 — Architecture is part of the suite (this repo's force multiplier)

The DDD boundaries are enforced by executable gates. They are tests; audit them as tests:

| Gate | Command | What it catches |
|---|---|---|
| Import contracts (23) | `uv run lint-imports` | Capability/feature reaching across a boundary it doesn't own |
| Structural rules | `ast-grep scan src/` | Concrete-error inheritance chains, ambient `datetime.now`/`uuid4` in domain |
| Worker discovery | `uv run worker-completeness` | Consumer/queue/beat metadata drift — the silent task-loss bug class |
| Migration chain | `uv run pytest tests/unit/test_migration_chain.py tests/unit/test_database_registry.py -q` | ORM moves that break Alembic autogenerate or the registry |
| Port contracts | `uv run pytest tests/unit -q` + adapter suites | Fake-vs-adapter drift |

- [x] `porttest/` coverage: every port with ≥2 implementations (in-memory fake + real adapter) runs one shared contract suite. **(2026-11-28: the auth account-store port gained a 10-test contract suite — and it immediately caught a real bug: the in-memory `set_verification_token_hash` crashed with a duplicate-kwarg TypeError on every call, uncallable since it was written. Ports beyond audit+auth land as you touch them.)** When you touch a port, port its contract test — fakes without contract tests drift from reality silently, and TESTING-RULES tells you to *prefer* fakes
- [ ] These gates run on every turn's verification; when one goes red from your change, fix the boundary — do not add the violation to `ignore_imports`

---

## Phase 6 — Performance and pipeline hygiene

- [x] Collection budget <10s. **(2026-11-27: 35–47s → 27–38s after removing the conftest MCP stubs; further reduction needs lazy imports in the LangGraph import chain — diminishing returns at 2,863 tests)**
- [x] Execution budget: unit ~5m at 2,805 tests. **(measured 4m08s–5m11s across runs; the p95 tail — graphiti cleanup, fakeredis teardown, worker-loop tests — dominates variance; optimize tail causes, never the average)**
- [x] Warnings budget: 131 → **5** (2026-11-27: setex deprecations, settings validator, ToolRuntime serializer schema, Neo4j driver leak all fixed at root). Ratchet the last 5 to zero, then make new warnings fail the build
- [ ] **Coverage-run hazard**: module-path coverage targets (`--cov=src.app.features...`) make pytest-cov import those modules *before* the scoped sys.modules shims exist → 103 collection errors ("Type already registered"). CI is safe (it uses path-based `--cov=src`). Always measure coverage with path-based targets.
- [ ] Per-test timeout stays (`--timeout=60`); it kills hangs, not flakiness — never use it to bless a slow boundary crossing
- [ ] Suite-size floor: an audit cutting >10% of the suite in one pass is doing Marie Kondo wrong. Deletions are per-test verdicts, not bulk amputation [L7]

---

## Audit Summary Template

```markdown
## Test Suite Audit Summary

**Date:** YYYY-MM-DD
**Auditor:**

### Statistics (baseline: 336 unit files / 2,805 tests, 2026-11-27)
- Tests deleted: X (each with a one-line reason)
- Tests rewritten: Y
- Tests moved to integration: Z

### Key findings
1. [Major issue]
2. [Major issue]
3. [Major issue]

### Anti-patterns detected
- [ ] Flaky: X · Mock-heavy: X files · Sleeps: X · sys.modules stubs: X files · Warnings: N

### Layer distribution
- Unit: 336 → X · Integration: 18 → X · Property: 2 → X

### Gate status
- [ ] lint-imports: N kept, 0 broken
- [ ] ast-grep scan: 0
- [ ] worker-completeness, migration chain: green
- [ ] Suite count vs floor 2,805: [unchanged | -N with reasons]

### Recommended actions
1. [Immediate delete list]
2. [Rewrite priority]
3. [Integration/property additions]
```

---

## Test Suite Audit Summary — 2026-11-27 (filled record)

**Auditor:** agent audit sessions, 2026-11-27

### Statistics
- Total tests before: 2,805 (unit) / 2,821 with property · **after: 2,863** (2,805 unit + 58 property)
- Tests deleted: 0 dead tests existed (Phase 1 verified twice); 3 tautological repository tests removed in the `test_repositories.py` rewrite
- Tests rewritten: 3 files (reliability, credit service, repositories) — choreography → observable state
- Tests relocated: 160 files (pre-DDD dirs → mirror layout), split: 1 of 3 large files (2 more in flight)

### Key findings
1. **Import-order landmine**: credits tests poisoned `sys.modules` with MagicMock parents; suite greenness depended on `ai/` sorting first. Fixed with path-shim + restore scoping.
2. **PEP 696 schema lie**: bare `ToolRuntime | None` annotations compiled to a `none` serializer schema — 21 warnings per run, zero failures. Fixed by parameterizing the generic.
3. **The mirroring commit recorded adds without deletions** — caught by auditing the tree after an OOM; HEAD briefly contained both test trees. Both halves now committed.

### Anti-patterns detected
- [x] Flaky: 1 timing race fixed (`test_stream_round_guarded` sleep→event wait); auto-retry absent (kept absent)
- [x] Mock overuse: 13 files flagged, 3 rewritten, rubric verdicts recorded (§5)
- [x] Sleep calls: unit sleeps are simulated hangs defeated by deadlines (kept) or removed (websocket TTL wait); integration waits on conditions
- [x] Mystery guests: 12 undocumented autouse fixtures → all documented; conftest stub blocks removed or scoped

### Layer distribution
- Unit: 336 files / 2,805 tests · Integration: 18 · **Property: 2 → 5 files, 16 → 58 tests** · E2E: 0 (by design)
- Trophy rebalancing (unit 336 → ~200) remains open: it proceeds file-by-file as repositories gain real-DB integration coverage (see porttest gap)

### Gate status (2026-11-28)
- [x] lint-imports: 22 kept, 1 broken — the broken contract is the user's in-flight untracked `retrieval_feedback.py` (capability → feature edge), not audit work
- [x] ast-grep: 1 error — the user's uncommitted `documents/domain/errors.py` D7 violation, not audit work
- [x] worker-completeness + migration chain + database registry: green (in the 2,805 run)
- [x] Suite count vs floor: 2,878 = 2,820 unit + 58 property — floor met; growth = property +42, split parities (28/28, 42/42, 43/43), and the user's in-flight +15

### Recommended actions
1. **`porttest/` is the biggest structural gap** — only audit has one; every port with ≥2 implementations needs the shared contract suite
2. Split `test_ingestion_truth_fidelity.py` + `test_relationship_extraction_pass.py` (in flight), then the 9 remaining >500-line files on touch
3. Extend `real_redis`/`requires_db` integration coverage for the repository layer before rewriting more score-2 unit files as integration

### Estimated confidence impact
- Current confidence: **High** for behavior coverage (2,863 tests, 5 warnings, no retries, order-independent collection)
- Post-refactor confidence: Higher once porttest suites cover the fake/adapter drift risk
- Risk areas remaining: `tests/unit/docs` hygiene tests reference docs-site paths by hand; remaining score-2 files; integration layer still thin vs Trophy target

---

## Salvaged checklists (from deleted docs)

### Crawler operational verification (from `docs/code-maintainability/crawl4ai.md`, deleted 2026-11-27)

That audit's Phase 7 test list, checked against the current suite. Landed coverage lives in `tests/unit/features/crawler/` (durable additions, egress, hardening, worker boundary) and `tests/integration/test_crawler_worker_execution.py`.

| Item | Status |
|---|---|
| Dependency init / event-loop safety | ✅ covered (durable additions) |
| Browser reuse/shutdown, worker ownership | ✅ covered (worker boundary) |
| Recursive partial failure, duplicate URLs, redirects | ✅ covered |
| Private IP / DNS rebinding / egress SSRF | ✅ covered (egress + preflight) |
| Cancellation, pagination (`crawl_get_page`/`chunk`/`search`/`cancel`) | ✅ covered (contract tools) |
| Agent output budgets | ✅ covered (hardening) |
| **Multilingual / Unicode / emoji chunking** | ❌ gap |
| **PDF handling end-to-end** | ❌ gap |
| **Cache corruption / Redis outage paths** | ❌ gap |
| **Rate-limit races** | ❌ gap |
| Malformed Markdown | ⚠️ partial (egress browser only) |

Add the four ❌ rows when touching the crawler — they are the residual operator-visible risks.

---

## Marie Kondo

For each test: hold it in mind, ask **"If I deleted this, would I sleep worse tonight?"** No → thank it for its service, delete. Yes → keep, then make it the best version of itself (§3.2: watch it fail once).

**The pile of tests that "might be useful someday" is where test suites go to die.**

**Deletion ledger (2026-11-28 Marie Kondo pass, all with per-test verdicts):**

| Test | Verdict | Reason |
|---|---|---|
| `test_get_postgres_db_cannot_see_result` | deleted | source-grep; behavioral sibling tests already prove commit/rollback/close |
| `test_get_postgres_db_commits_on_clean_exit` (dead scaffolding) | stripped | undriven generator + duplicate mock setup before the real asserts |
| `test_without_rollback_next_stmt_raises_pending` | deleted | tautology — proves the mock raises what its own side_effect raises |
| `test_credit_repository_{balance,note}_update_is_compare_and_set` | deleted+replaced | getsource text greps superseded by compiled-SQL CAS assertions + scripted lost-race conflict (`test_repositories.py::TestCreditRepositoryCAS`) |
| `tests/performance/todo.md` | deleted | stale personal checklist in the tests tree |
| `tests/unit/examples/test_circuit_breaker_example.py` | relocated | platform-resilience test misfiled under examples |

**KEPT on judgment** — getsource/negative-capability pins guarding real invariants: `test_filter_surface.py` (every repo branch embeds the shared tenant filter — a missing block is a tenant leak), `test_agent_memory_service.py` (`cognify(` must be unreachable — cost/security absence pin), `test_outbox_stamp.py` (compiles the embedded SQL and asserts CAST rendering — behavior, not text), `test_throwaway_graph_resilience.py` (retries live at the seam, not node bodies). Floor: 2,890 → 2,888 (−4 deleted, +3 replacements).
