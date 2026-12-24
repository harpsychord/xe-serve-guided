# ADR-011: Attention Temperature Scaling for QSA (`--attn-temp-scale`)

- **Status:** Accepted (implemented; documented post-hoc)
- **Date:** 2026-12-24 (shipped 2026-12-22)
- **Scope:** Qwen4 QSA attention path — `src/attn_temp_scale.hpp`, `src/qwen4_model.cpp`, `src/main.cpp`, CLI surface
- **Supersedes:** nothing; independent of ADR-009/010 (constrained decoding)

## Context

QSA attention computes `softmax(QK^T / sqrt(d))` with a fixed temperature of `1/sqrt(head_dim)`. There was no runtime knob to alter the sharpness of that distribution. Two failure modes motivated a knob:

- **Repetition loops:** generations that collapse into repetitive cycles benefit from a *flatter* attention distribution (factor `< 1.0`).
- **Under-committed output:** occasionally the opposite is wanted — a sharper distribution (factor `> 1.0`).

Without a knob, the only levers were prompt engineering or sampling parameters, neither of which touches the attention distribution itself.

## Decision

Expose the QSA attention scale as a user-tunable factor via `--attn-temp-scale <F>`:

- **Range:** `[0.1, 10.0]`, default `1.0` (exact no-op). Values `< 1.0` flatten the attention distribution (reduce repetition loops); `> 1.0` sharpens it.
- **Application point:** every QSA call site multiplies the canonical scale: `scale = (1 / sqrt(head_dim)) * factor`. Three sites in `src/qwen4_model.cpp` cover prefill/decode, MTP slots, and multi-slot steps.
- **Fail-closed validation:** out-of-range, NaN, and non-numeric input are rejected at parse time, not clamped.
- **Propagation:** the factor is copied into every TP rank (`tp_engine.cfg_` + all ranks) and every PP stage (`pp_engine.cfg_` + all ranks), so heterogeneous execution never mixes scaled and unscaled attention.
- **Flag-only:** no environment-variable fallback. An initial `XE_ATTN_TEMP_SCALE` env var was removed in favor of the single flag surface (commit `8031bd7`).
- **Test coverage:** `tests/test_attn_temp_scale_cpu.cpp` (wired into `tests/cpu_suites.py`), covering range validation, fail-closed rejects, and sub-1.0 flattening.

## History

| Commit | Change |
|---|---|
| `3a92241` | Initial feature: `--attn-temp-scale` for QSA attention temperature scaling |
| `25f3dff` | Widened range to `[0.1, 10.0]` so flattening (`< 1.0`) is reachable |
| `1364a5a` | Fix: the range widening had not actually landed (`kMin` still old value) |
| `e07bc98` | Added flag to `print_usage()` |
| `9e7be83` | Wired `test_attn_temp_scale_cpu` into `cpu_suites.py` |
| `8031bd7` | Flag-only refactor: dropped `XE_ATTN_TEMP_SCALE` env var; `enabled()` now means `factor != 1.0` |

## Consequences

- **Positive:** runtime-tunable repetition-loop mitigation with no rebuild; default `1.0` guarantees zero behavior change for existing deployments; TP/PP propagation means no per-rank configuration drift.
- **Negative:** one more CLI knob to document; the `[0.1, 10.0]` bounds are a judgment call, not a measured optimum — effective values are workload-dependent and must be found empirically per deployment.
- **Non-goals:** this does not touch sampling temperature (top-p/top-k) or speculative-decoding verify temperature; those remain separate controls.

## Alternatives considered

- **Sampling-temperature only:** rejected — sampling temperature rescales logits post-hoc and does not address attention-distribution sharpness, which is where repetition loops originate in the observed failures.
- **Environment variable configuration:** removed (`8031bd7`); a single CLI flag keeps the configuration surface explicit and per-invocation.
- **Clamping instead of rejecting out-of-range values:** rejected — fail-closed validation is the engine-wide convention (see `EXL3 fail-closed` invariants); silently clamping a mistyped flag would hide operator error.