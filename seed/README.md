# Seed: recurring upstream syncs

Read this first. Then read STATE.md for what is true right now.

This folder tracks the recurring merge of `upstream/main` (SergiioB/xe-serve)
into this fork. Each sync is one **cycle**: assess -> merge -> resolve ->
verify -> record. The cycle log lives in JOURNAL.md; durable lessons go in
KNOWLEDGE.md. STATE.md always describes the *current* cycle only.

Cycle procedure (one row per sync, keep them all):

1. `git fetch upstream` — record `upstream/main` SHA and version tag.
2. Dry-run: `git merge-tree --write-tree main upstream/main` — count
   conflicts, list files. Record in STATE.md before touching anything.
3. Branch `merge/upstream-<version>` from `main`.
4. Merge `upstream/main`. Resolve in dependency order (see KNOWLEDGE.md).
5. Verify: `python3 tests/audit_static.py`, then `python3 tests/cpu_suites.py`.
6. Append a cycle entry to JOURNAL.md, rewrite STATE.md for the next cycle.
7. Merge to main only after verification passes; push only on request.