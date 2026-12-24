# KNOWLEDGE — durable lessons across sync cycles

## Merge mechanics
- `git merge-tree --write-tree main upstream/main` gives a dry-run conflict
  map without touching the working tree. Use it before every cycle.
- Resolve in dependency order: build system -> core logic -> interfaces ->
  tests -> changelog. (CMakeLists -> structured_output -> http_server ->
  main.cpp -> Dockerfile -> CHANGELOG -> cpu_suites.)
- Never merge directly to main; branch first, verify, then fast-forward.

## Upstream characteristics (as of v0.19.0)
- Upstream moves fast: 307 commits between our base and v0.19.0.
- Hot files that conflict every cycle: src/main.cpp, src/http_server.cpp,
  src/structured_output.cpp, CMakeLists.txt, tests/cpu_suites.py.
- Watch for: kernel-pack SHA changes (0-spill gate), new model families,
  iGPU additions (Lunar Lake / Panther Lake), Windows MSVC port.

## Local divergences to preserve every cycle
- Guidance system (Ed25519-sealed guidance set, container rebuilds).
- Header grammar / constrained decoding (ADR-009, ADR-010).
- attn-temp-scale flag.
- SEAL-signed guidance set + custom CI wiring.

## Verification gates (every cycle, no exceptions)
- `python3 tests/audit_static.py` — all gates green.
- `python3 tests/cpu_suites.py` — full suite.
- Kernel pack SHA + 0-spill gate re-checked after any kernel-pack change.