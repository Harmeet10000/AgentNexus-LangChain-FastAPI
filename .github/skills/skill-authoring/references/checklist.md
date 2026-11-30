# The four-part checklist

Use this when authoring or reviewing a skill. Work the four parts in order; a
failure in the trigger makes the rest irrelevant, and sediment in the body
survives every later edit unless you prune it deliberately.

## 1. Trigger

The description is the entire trigger mechanism. At startup an agent sees only
`name` and `description`; it reads the body only when it decides to activate.

- **Prefer manual invocation** for workflows that should not start on their own.
  The open spec has no field for this, so encode it in the description and the
  first body line. Some harnesses support a vendor field (`disable-model-invocation: true`
  in Claude Code); adding it is optional and reduces portability.
- **Write in third person** when the description is injected into a system
  prompt. "Writes release notes" not "I can help you write release notes".
- **Lead with user intent**, not implementation: what is the user trying to do?
- **Be pushy about context.** List situations where the skill applies even if
  the user never names the domain or the skill.
- **Avoid near misses.** Add a boundary where an adjacent task shares keywords
  but needs different work.
- **Keep it short.** A few sentences; hard cap 1024 characters. Every extra
  word is paid by every agent on every task.
- Remember that agents often skip skills for one-step requests they can already
  handle. That is correct behavior, not a trigger bug.

Test with realistic prompts: file paths, casual phrasing, typos, terse
requests, and near-miss negatives. Use train queries to change the description
and held-out validation queries to judge the result. Optimize the *category* a
failing query represents, not its literal keywords.

## 2. Structure

A skill is a directory: `SKILL.md` is required; `scripts/`, `references/`, and
`assets/` are optional. Keep the body under 500 lines and about 5000 tokens.

Split the body into:

- **Steps** — the procedure the agent follows on every run.
- **References** — material needed only on some branches.

A context pointer is a sentence that says *when* to load a reference, not that
one exists. "Read `references/api-errors.md` if the response is non-2xx" works;
"see references for details" does not. On activation the agent loads the whole
`SKILL.md`, so anything irrelevant on the current branch competes for attention.

Design the skill as one coherent unit of work, like a well-scoped function. If
two skills must always load together, they are one skill. If one skill covers a
workflow plus its adjacent administration, it is probably two.

Use a working example over exhaustive documentation. Cover the common case and
one real edge case; let the agent's judgment handle the long tail.

## 3. Steering

Steering is what makes an agent follow the procedure instead of improvising.

- **Leading words** are dense terms that already carry the right mental model
  ("vertical slice", "one-way door", "source of truth"). Put them early in the
  step they govern. They align reasoning without a paragraph of explanation.
- **Leg work** is the missing intermediate action between two steps the agent
  keeps jumping. When a step fails in practice, add the concrete action it
  skipped — read the schema, open the file, list the callers — not another
  imperative like "be careful".
- **Split multi-phase work.** A single skill containing several phases invites
  the agent to race ahead to the final state. Separate skills keep it on the
  current phase.
- **Match specificity to fragility.** Be prescriptive when order, format, or a
  command must be exact. Give freedom when several approaches are valid; in
  that case explain *why*, since an agent that understands the purpose adapts
  better than one following a brittle rule.
- **Provide defaults, not menus.** Name the default first, then one brief
  alternative with its condition.

## 4. Pruning

Prune after drafting and after every real execution, using the trace as well as
the final output.

- **Duplication** — one source of truth per rule. If `AGENTS.md`, a skill, and a
  reference all say it, pick one owner and point to it.
- **Sediment** — stale legacy text that was true for an older model, tool, or
  codebase. Delete it; do not soften it.
- **No-ops** — instructions that do not change behavior. If removing a line
  cannot change what the agent does, remove the line.
- **The test**: "Would the agent get this wrong without this sentence?" If no,
  cut it. If unsure, test it. If the agent handles the whole task correctly
  without the skill, the skill may have no reason to exist.

Signs of a bloated skill in a trace: the agent tries several approaches before
finding the one you meant, follows instructions irrelevant to the task, or
pursues paths you never intended because an option was presented as equally
valid. Each is a pruning signal, not a reason to add more text.
