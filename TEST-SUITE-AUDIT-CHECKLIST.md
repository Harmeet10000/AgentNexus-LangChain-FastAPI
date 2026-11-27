# Test Suite Audit Checklist

Operational companion to [`.opencode/instructions/TESTING-RULES.md`](.opencode/instructions/TESTING-RULES.md) (the philosophy — read it first). Where the rules say *what to believe*, this checklist says *what to do*: a systematic pass that separates tests buying real confidence from tests buying false confidence. Lesson citations (`L1`–`L10`) point to [`docs/learning/lessons/`](docs/learning/lessons/).

## Measured baseline (2026-11-27, default addopts)

| Layer | Files | Notes |
|---|---:|---|
| `tests/unit/` | ~336 | 2,805 unit tests; collection 27–38s (post-stub-removal); full run: ~4–5m |
| `tests/integration/` | 18 | runs in CI (`pytest -m integration`) |
| `tests/property/` | 3 | 16 tests total (exemplars + `test_rank_fusion_properties.py`) — expand, don't rewrite |
| `tests/e2e/` | 0 | fine; scarce by design [L5] |
| `tests/smoke/` | 1 | deploy sanity |

Known debt after the 2026-11-27 audit pass: 13 mock-heavy files scored per §3.1 — verdicts: 12 keep-with-fixes, 1 rewrite-as-integration (`features/billing/credits/test_repositories.py`); top rewrites are `test_repositories.py` → real-DB integration, `test_credit_service.py` → in-memory ledger fake, `test_reliability_system.py` → FakeRedis state asserts. `sys.modules` stubbing reduced to one deliberate block (`token_audit_log`); the 12 `app.mcp` stubs are gone (lazy `__getattr__` exporter verified). Mirroring: the 14 pre-DDD legacy dirs are relocated under `tests/unit/{features,capabilities,platform}/` (2026-11-27). One `porttest/` suite (audit only). Residual warning bugs: Neo4j driver closes + serializer `context` typing (tracked below).

**Suite floor: 2,821** (2,805 unit + 16 property, default addopts). A count drop without documented per-test deletions is a red flag, not a win.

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
- [ ] Delete any test that only `pass`es or asserts `True` — it verifies that pytest runs, nothing else

### 1.2 Duplicate tests
```bash
rg "^def test_|^async def test_" tests/ -g '*.py' | sed 's/.*def //' | cut -d'(' -f1 | sort | uniq -d
```
- [ ] Merge true duplicates. Two files testing the same claim at different layers is *not* a duplicate — keep the higher-confidence one (usually integration)

### 1.3 Tests for deleted code + structural mirroring
`tests/unit/` still contains pre-DDD top-level dirs (`ai/ auth/ billing/ celery/ connections/ credits/ docs/ examples/ middleware/ observability/ payments/ retrieval/ resilience/ shared/`) while source lives under `src/app/{features,platform,capabilities,kernel}`.

- [ ] Inventory: `ls tests/unit/` vs `ls src/app/features/ src/app/platform/ src/app/capabilities/ src/app/kernel/`
- [ ] Move test dirs in the same commit as their source moves (DDD risk register: test-mirroring drift = High)
- [ ] Node-ID inventory gate: `uv run pytest tests/unit --collect-only -q | tail -1` must not drop across a move. 2,805 is the floor; every deletion below it needs a documented reason
- [ ] Delete tests for modules that no longer exist

---

## Phase 2 — Anti-pattern detection [L8]

### 2.1 Mock overuse
```bash
rg "mock\(|Mock\(" tests/unit --count-matches | sort -t: -k2 -nr | head -20
```
- [ ] Flag files with >10 mock usages (11 files at baseline)
- [ ] Heuristic: mocking your own repository/service to test your own class = testing implementation [L3]
- [ ] Doubles discipline (full table in TESTING-RULES): stubs answer queries, mocks verify only commands whose interaction *is* the outcome (e.g. "email sent"), prefer fakes for stateful deps, never mock what you don't own

### 2.2 Sleep calls
```bash
rg "sleep\(" tests/ --type py
```
- [ ] Unit tests with sleep are bugs. Integration tests wait on conditions, never on clocks

### 2.3 Assertion roulette
- [ ] Multi-assert tests need messages on the load-bearing asserts: `assert x == y, f"expected {y}, got {x}"`. Every failure must read like a bug report someone already wrote for you

### 2.4 Mystery guest + interpreter-global state
```bash
rg "@pytest.fixture\(autouse=True\)" tests/ -A 5
rg "sys\.modules" tests/ -l
```
- [ ] Test bodies readable top-to-bottom; inputs visible in the test, not in a fixture three files up
- [ ] `sys.modules` stubbing (5 files today; `tests/unit/celery/test_runtime_isolation.py` alone has 6) is mystery-guest at scale: it mutates interpreter-global state, depends on import order, and leaks between tests. Confine behind fixtures that restore state, or replace with real module boundaries
- [ ] `tests/conftest.py` (331 lines) — shared machinery stays boring setup only; over-DRY test code recreates mystery guest at scale [L8]

### 2.5 Uncontrolled externals — the kernel ports make this a choice
This repo ships `Clock` and `IdGenerator` ports in `app.kernel` and has `fakeredis` installed. Determinism is one injection away:
- [ ] No `monkeypatch` on `datetime`/`uuid` in tests of port-consuming code — inject a fixed `Clock`/`IdGenerator` instead. Monkeypatching time is a smell that the code under test bypasses the port
- [ ] Redis: fakeredis for unit, `real_redis` marker for integration — already wired; keep it
- [ ] Hypothesis-controlled randomness is fine; ambient time/random in production-path tests is not

### 2.6 No auto-retry, ever [L5, L8]
- [ ] No `pytest-rerunfailures`/retry plugins in pyproject (currently clean — keep it clean). Retry launders nondeterminism; the nondeterminism stays in the product while the suite stops reporting it. Quarantine flaky tests (mark + file issue) and fix root causes: shared state, sleeps, uncontrolled externals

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

### 3.2 Watch every survivor fail once [L10]
"A test you've never seen fail proves nothing." For each test scoring ≥3:
- [ ] Deliberately break the guarded behavior (one-line source change), run the test, watch it go red, revert. Silent green = the test asserts choreography or nothing at all
- [ ] A vacuous green is the same failure this repo already names for architecture contracts: "add enforcement only after code satisfies it"

### 3.3 Erasing the red [L8]
- [ ] A failing test is *explained* before the test file is touched: real bug → fix code; outdated expectation → consciously update, with the reason in the commit message. Loosening an assert without that sentence converts a safety sensor into decoration

### 3.4 Large files and parametrization
```bash
find tests/ -name "*.py" -exec wc -l {} \; | awk '$1 > 500 {print $0}'
rg "def test_.*_case_1|def test_.*_case_2" tests/
```
- [ ] Split >500-line files by behavior, merge near-identical cases via `@pytest.mark.parametrize`
- [ ] Is the file testing one thing or many? Sprawl (e.g. 1,500-line "adversarial contracts" files) usually hides several dead or duplicated claims

---

## Phase 4 — Layer distribution (Trophy)

| Layer | Now | Target | Direction |
|---|---:|---|---|
| Unit | 336 files / 2,805 tests | ~150–200 files; domain logic + contracts only | shrink |
| Integration | 18 | 40–60 — the prize [L4] | grow |
| Property | 2 | 10–20 domain invariants | grow |
| E2E | 0 | critical journeys only, scarce | fine |

- CI already runs both gates (`pytest tests/` with coverage, `pytest -m integration`) — red means stop [L9]. Never move a gate to advisory: a gate everyone bypasses is decoration
- [ ] Unit tests hitting real DB/Redis → move to integration (`requires_db` and `real_redis` markers exist for this)
- [ ] Unit tests mocking everything → delete or rewrite as integration
- [ ] Property candidates (follow the two exemplars): billing rounding/currency bounds, credit consumption order + balance monotonicity, chunk overlap/size bounds, ranking scores bounded [0,1] and stable under input permutation, proration sums = whole, outbox dedup
- [ ] Result-pattern economics: users feel `Failure` branches. Every reachable failure branch of a `Result`-returning use case gets ≥1 test; trivial getters get none [L7]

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

- [ ] `porttest/` coverage: every port with ≥2 implementations (in-memory fake + real adapter) runs one shared contract suite. Today only `audit` has one. When you touch a port, port its contract test — fakes without contract tests drift from reality silently, and TESTING-RULES tells you to *prefer* fakes
- [ ] These gates run on every turn's verification; when one goes red from your change, fix the boundary — do not add the violation to `ignore_imports`

---

## Phase 6 — Performance and pipeline hygiene

- [ ] Collection budget <10s (now 35–47s). Fix = trim root `conftest.py` imports, delete `sys.modules` stubs, lazy-import heavy clients in test helpers. Collection time is paid on every inner-loop run — it compounds into "nobody runs the suite locally" [L1]
- [ ] Execution budget: unit currently ~5m at 2,805 tests — keep shrinking (collection overhead + per-test cost both compound); integration <5 min
- [ ] Warnings budget: 131 today → ratchet toward 0. Deprecation warnings are failures with a delay; once at zero, new warnings fail the build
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
