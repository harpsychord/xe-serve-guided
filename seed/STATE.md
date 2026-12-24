# STATE — upstream sync

Last updated: 2026-12-24
Current cycle: v0.19.0 (cycle #1)

## Where things stand
- Fork main: `e596b18` (pushed to guided/main).
- Upstream: v0.19.0, 307 commits ahead of merge-base f35b160.
- Working branch: `merge/upstream-v0.19.0` (from main, no commits yet).
- Merge NOT performed. Working tree clean except this seed folder.

## Conflict surface (dry-run, 2026-12-24)
8 files, 13 hunks:
CHANGELOG.md (1), CMakeLists.txt (2), Dockerfile (2),
src/http_server.cpp (2), src/http_server.hpp (1), src/main.cpp (2),
src/structured_output.cpp (2), tests/cpu_suites.py (1).

## Next action
Execute the merge on `merge/upstream-v0.19.0` per README cycle steps.
Resolution order: CMakeLists -> structured_output -> http_server ->
main.cpp -> Dockerfile -> CHANGELOG -> cpu_suites.

## Locked decisions
- Fast-forward only for fork syncs; no squash.
- Merges land on a branch first, never directly on main.
- Push to guided/main only on explicit request.