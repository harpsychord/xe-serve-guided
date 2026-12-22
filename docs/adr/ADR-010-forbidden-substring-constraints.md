# ADR-010: Forbidden-Substring Constraints (Deferred)

- **Status:** Proposed — intentionally not implemented
- **Date:** 2026-12-22
- **Scope:** `StructuredOutput` / `StructuredConstraintSpec`, `http_server.cpp` constraint wiring
- **Depends on:** ADR-009 (header-constrained decoding) as the architectural precedent

## Context

ADR-009 added a *positive* constraint: the model must produce a specific prefix (the guidance header). The complementary operation is a *negative* constraint: the model must never produce a specific substring. The motivating case is banning em dashes (`—`) from output, but the mechanism generalizes to any forbidden substring or substring set.

Current state: no mechanism exists to express "this token sequence must never appear in the output." The `StructuredConstraintSpec` enum has `None`, `JsonObject`, `JsonSchema`, and `HeaderPrefix`. None of these express a prohibition.

## Proposed design

A new constraint mode, `Mode::ForbiddenSubstrings`, carrying a list of forbidden byte sequences (e.g. `{"—", "—", "--"}`).

### Mechanics

- At mask time, for each candidate token: decode its bytes, check whether any forbidden substring appears. If yes, block the token (set logit to -inf).
- No DFA state, no "release" condition, no progress tracking. The constraint is stateless and applies for the entire generation.
- Implementation is a per-token filter inside the existing `mask()` / `prepare_gpu_bitmask()` path — a substring search over the token's decoded bytes against the forbidden list.

### Why this is simpler than the header constraint

| | Header (ADR-009) | Forbidden substring |
|---|---|---|
| State | DFA with transitions | None |
| Completion | Released after header | Never (runs entire generation) |
| Token check | "Does this token keep the DFA alive?" | "Does this token contain a banned substring?" |
| Complexity | O(vocab × DFA states) | O(vocab × patterns × token_len) |

The forbidden-substring check is strictly cheaper per token than the header DFA walk. No state machine, no release logic, no checkpoint/restore interaction.

### Integration point

Same wiring point as ADR-009: `http_server.cpp` where `greq.structured` is built. A new `StructuredConstraintSpec` variant or a composable constraint list (the header constraint and a forbidden-substring constraint could coexist on the same request).

### Composition with existing constraints

The header constraint (ADR-009) and a forbidden-substring constraint are orthogonal: the header constrains a prefix, the ban constrains the entire output. Both can be active simultaneously. The mask is the intersection of both constraints' allowed-token sets.

## Motivation

Em dashes (and their `--` ASCII approximation) are a stylistic tell that reads as machine-generated to many readers. Users who want natural-looking prose want a hard guarantee, not a prompt instruction the model may or may not follow. A constrained-decoding ban is unconditional: the token simply cannot be emitted.

Other candidate uses: banning specific brand names, banned phrases, PII patterns, or any fixed byte sequence that must not appear.

## Status rationale for deferral

Not implemented yet. Priority is on:
1. Stabilizing and testing the header constraint (ADR-009) in production.
2. Validating attention-temperature scaling behavior under load.
3. Letting the header constraint prove itself before adding a second constraint type.

When revisited, the implementation is estimated at < 100 lines of new code (the substring check is trivial; the integration into `StructuredOutput` and the spec enum is mechanical).

## Alternatives considered

- **Post-hoc regex replacement:** rejected — same post-hoc problem as the header validator; the model already emitted the character.
- **Prompt-level instruction ("never use em dashes"):** rejected — same compliance lottery that ADR-009's context section documents. Soft instructions lose to the learned prior.
- **Logit bias (subtract from specific token logits):** fragile, model-dependent, doesn't generalize across tokenizations of the same substring.