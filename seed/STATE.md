# STATE — upstream sync

Last updated: 2026-12-24
Current cycle: v0.19.0 — COMPLETE

## Where things stand
- Merge committed: `c30a562` on `merge/upstream-v0.19.0` (merged upstream/main v0.19.0).
- Verification: xe-serve builds clean; static audit gates pass; full CPU suite 267/267.
- Not yet done: fast-forward `main` to this branch; push (only on request).

## Next cycle trigger
- When upstream ships v0.20.0 (or whenever a sync is requested): fetch upstream,
  re-run the cycle from README.md, expect conflicts concentrated in
  http_server.cpp / main.cpp / structured_output.cpp / CMakeLists.txt again.