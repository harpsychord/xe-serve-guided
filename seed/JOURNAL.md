# JOURNAL — append-only, one entry per sync cycle

## Cycle 1 — v0.19.0 (2026-12-24)
- Created branch `merge/upstream-v0.19.0` from main (e596b18).
- Dry-run merge analysis: 307 upstream commits, 8 conflicting files, 13 hunks.
- Seed structure planted; merge NOT performed. Awaiting go-ahead.- Merge executed: all 8 conflicts resolved (CMakeLists, Dockerfile, CHANGELOG,
  http_server.{hpp,cpp}, main.cpp, structured_output.cpp, cpu_suites.py).
- Fixed merge fallout: Checkpoint::live_state missing-initializer in header-mode
  save_state() (upstream added the field; header path needed explicit nullptr).
- Verified: xe-serve builds; audit_static gates pass; cpu_suites 267/267.
- Merge commit c30a562 on merge/upstream-v0.19.0. Cycle 1 complete.
