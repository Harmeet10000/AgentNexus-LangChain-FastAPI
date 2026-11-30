---
name: skill-authoring
description: Writes, reviews, and prunes Agent Skills against the open SKILL.md spec and a four-part checklist (trigger, structure, steering, pruning). Use when the user explicitly asks to create, review, fix, or trim a SKILL.md or a skill directory, or to design trigger-eval queries for a skill. Invoke manually only; do not auto-activate for ordinary coding tasks.
---

# Skill Authoring

Manually invoked. Do not apply this skill to ordinary coding tasks. If your
harness auto-loads skills from descriptions, ignore the activation unless the
user actually asked for skill work — this file uses only portable frontmatter,
so it cannot enforce manual invocation on its own.

The output is one skill directory: a lean `SKILL.md` plus only the supporting
files the task justifies (`references/`, `scripts/`, `assets/`, `evals/`).

## Load order

Read only what the current step needs.

| Step | Read |
| --- | --- |
| Any authoring or review | `references/checklist.md` |
| Frontmatter fields, name rules, size limits | `references/spec-quickref.md` |
| Creating a new skill from scratch | `assets/SKILL.md.template` |
| Testing or rewriting a description | `evals/train-queries.json` and `evals/validation-queries.json` |

## Procedure

1. **Ground it in real expertise.** Use a completed task, a runbook, review
   comments, or a recorded failure — not a generic "best practices" article.
   Capture the steps that worked, the corrections the user made, the input and
   output shapes, and the facts the agent could not have inferred. If there is
   no such source, ask for one before writing.

2. **Decide the trigger.** Prefer a manually invoked skill for procedures that
   should not run unprompted. Write the description as a third-person statement
   of what the skill does plus explicit "use when" contexts and trigger words.
   Include cases where the user does not name the domain. Keep it under 1024
   characters and specific enough to avoid near-miss false triggers.

3. **Write portable frontmatter.** Only `name` and `description` are required.
   The name must be lowercase hyphens and match the parent directory. Add
   optional fields only when they carry real information.

4. **Write steps, not an essay.** Sections are short, ordered, and verb-first.
   State what the agent should do, what to read, and what to produce. Prefer a
   default with one brief escape hatch over a menu of equal options.

5. **Move branching detail out.** Keep `SKILL.md` under 500 lines and roughly
   5000 tokens. Put material that is not needed on every run in `references/`,
   and tell the agent exactly when to load each file: "Read
   `references/errors.md` when the API returns non-2xx", not "see references".

6. **Steer, do not plead.** Use dense domain terms that carry prior knowledge.
   Add the missing per-step leg work where the agent has been seen to skip or
   guess. For multi-phase work, split into separate skills so the agent focuses
   on the current phase instead of racing to the final goal.

7. **Prune.** For every line ask: would the agent get this wrong without it?
   Delete duplication (one source of truth), sediment (stale legacy text), and
   no-ops (instructions that do not change behavior).

8. **Validate.** Run the bundled checker against the target skill directory:

   ```bash
   bash scripts/validate-skill.sh <path-to-skill-directory>
   ```

   Fix every reported failure. The checker is intentionally dependency-free.

9. **Test the trigger.** Run the eval queries in `evals/`: roughly 10
   should-trigger and 10 should-not-trigger prompts, split 60/40 into train and
   validation. Three runs per query; a should-trigger query passes above a 0.5
   trigger rate, a should-not-trigger query passes below it. Change the
   description from train failures only, keep validation untouched until the
   final check, and pick the iteration with the best validation rate, not the
   last one.

## Done criteria

- Portable frontmatter is valid and the name matches the directory.
- `SKILL.md` is under 500 lines and every reference link resolves.
- Every step changes behavior; no sediment or duplicate rules remain.
- The validator exits zero.
- Trigger rates on the held-out queries meet the thresholds.

## Sources

- [Agent Skills specification](https://agentskills.io/specification)
- [Best practices for skill creators](https://agentskills.io/skill-creation/best-practices)
- [Optimizing skill descriptions](https://agentskills.io/skill-creation/optimizing-descriptions)
