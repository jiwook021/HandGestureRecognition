---
name: handgesture-graph
description: Use when building or refreshing the repo's knowledge graph so future sessions navigate the codebase via the Obsidian vault / agent wiki instead of reading all the source, saving tokens. Run after code is generated or changed.
trigger: /handgesture-graph
---

# handgesture-graph

## Overview

A thin procedural skill that drives the global `graphify` skill over this repository to
produce an Obsidian knowledge graph plus an agent-crawlable wiki. Future sessions read the
wiki instead of grepping full source — that's the token-saving win.

**REQUIRED:** This delegates to the global `graphify` skill (invoke it via the Skill tool;
do not reimplement it). Run it only after `handgesture-train` / `handgesture-infer` have emitted source.

## When to Use

- After codegen produces or changes files under `src/`.
- Before a session that needs to understand the codebase — read the graph first.

Do NOT run it on an empty repo (nothing to graph yet).

## Procedure

| Situation | Command |
|:--|:--|
| First full build | `/graphify . --obsidian --wiki` |
| Incremental refresh after changes | `/graphify . --update` |

Outputs land in `graphify-out/`:
- **Obsidian vault** — human-browsable linked notes.
- **Agent wiki** — `index.md` + one article per community; this is what Claude reads.

## How to consume it (token savings)

Before grepping or reading full files in `src/`, **read `graphify-out/`'s wiki `index.md`
and the relevant community articles** to locate the right module, then open only that file.
This avoids loading the whole codebase into context.

## Common Mistakes

- **Stale graph** — code changed but the graph wasn't refreshed; re-run `--update` after
  every codegen pass (`handgesture-train` / `handgesture-infer`).
- **Running before any source exists** — graphify has nothing to extract.
- **Reimplementing graphify** — always delegate to the global skill.
