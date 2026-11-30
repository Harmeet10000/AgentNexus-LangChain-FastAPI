# Portable spec quick reference

Condensed from the Agent Skills open standard. This file contains only facts a
skill author must get right; see the sources at the end for the full text.

## Directory

```
skill-name/
├── SKILL.md          # required: frontmatter + instructions
├── scripts/          # optional: executable code
├── references/       # optional: documentation
├── assets/           # optional: templates and resources
└── ...               # any other files or directories
```

The `name` in frontmatter must equal the directory name.

## Frontmatter

| Field | Required | Constraints |
| --- | --- | --- |
| `name` | yes | 1-64 chars, lowercase alphanumeric and hyphens, no leading, trailing, or consecutive hyphens, matches directory |
| `description` | yes | 1-1024 chars, non-empty, says what the skill does and when to use it |
| `license` | no | license name or bundled license file |
| `compatibility` | no | 1-500 chars; environment requirements only when they exist |
| `metadata` | no | map of string keys to string values |
| `allowed-tools` | no | experimental; space-separated pre-approved tools |

Most skills need only `name` and `description`.

A good description names both the work and the triggering contexts, with
keywords the agent can match against user intent. "Helps with PDFs" is too
thin; name the operations and the signals that should cause activation.

## Body

No format restrictions. Useful sections are numbered steps, input/output
examples, and edge cases the agent would otherwise get wrong.

## Progressive disclosure

1. Discovery: `name` and `description` only, loaded for every available skill.
2. Activation: the full `SKILL.md` body, loaded when the skill is selected.
3. Execution: `references/`, `scripts/`, and `assets/` loaded only as needed.

Keep `SKILL.md` under 500 lines and roughly 5000 tokens. Give each reference a
specific load condition rather than a general invitation.

## Description optimization loop

1. Write roughly 20 realistic queries: 8-10 should-trigger, 8-10 near-miss
   should-not-trigger. Include paths, typos, terse and verbose phrasings.
2. Split 60/40 into train and validation with a proportional class mix.
3. Run each query at least three times; compute trigger rate. Thresholds:
   above 0.5 for should-trigger, below 0.5 for should-not-trigger.
4. Change the description using train failures only. Generalize the category;
   do not paste in the failing query's exact words.
5. Check validation only after a change. Pick the iteration with the best
   validation rate, not the last iteration.

## Sources

- https://agentskills.io/specification
- https://agentskills.io/skill-creation/best-practices
- https://agentskills.io/skill-creation/optimizing-descriptions
