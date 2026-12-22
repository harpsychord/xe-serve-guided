# ADR-009: Header Enforcement via Constrained Decoding

- **Status:** Accepted
- **Date:** 2026-12-22
- **Scope:** Guidance reply-header enforcement (`GuidanceValidator` / `--enforce-guidance` path), `StructuredOutput` / `JsonGrammar` machinery, `http_server.cpp` generation setup.
- **Supersedes:** nothing; complements ADR-008 (which deprecated `--strict-guidance`). This ADR removes the need for strict-mode replay to achieve header compliance.

## Context

The guidance set requires every reply to open with a header line:

```
Status: <complete | pending input | incomplete | cannot verify>; Responsible owner: <person>; Author: <person or assistant>; Date: <YYYY-MM-DD>; Scope: <task or subject>
```

Today that requirement is enforced *after the fact*: `GuidanceValidator::validate_reply` regex-checks the finished reply, `--enforce-guidance` records the verdict, and `--strict-guidance` (deprecated by ADR-008) withholds or replays the reply. Enforcement is therefore post-hoc: the model can always emit a non-compliant reply, and the only remedies are rejection or replay.

Three enforcement strategies were evaluated:

| Option | Mechanism | Outcome |
|---|---|---|
| A. Harden validate-and-retry | Tighten the regex, retry with correction note | **Rejected.** Does not tell the model to correct itself; still post-hoc. |
| B. Prefill the header skeleton | Force a `Status: ` prefix before generation | **Rejected.** The generation must come from the model; a prefilled skeleton is not generation. |
| C. Constrained decoding | Extend the existing `StructuredOutput` / `JsonGrammar` DFA machinery with a header grammar; mask logits so a non-conforming header is unrepresentable | **Accepted.** |
| D. Hybrid (prefill + validator backstop) | B + A | **Rejected.** Same objection as B. |

Option C reuses machinery that already exists and is exercised in production: `StructuredOutput` applies a DFA-derived token mask per step (`mask()`, `prepare_gpu_bitmask()`, `accept()`), handles thinking-mode interaction, checkpoint/restore, and GPU bitmask views. The header is a far smaller language than JSON: a fixed literal scaffold with a handful of free-text fields.

## Decision

Enforce the reply header by constrained decoding, always on when a guidance set is loaded. No new flag.

### DFA design

A small DFA over the header template:

```
"Status: " <free> "; Responsible owner: " <free> "; Author: " <free>
           "; Date: " YYYY-MM-DD "; Scope: " <free-to-EOL>
```

- **Literal scaffold** (`Status: `, `; Responsible owner: `, `; Author: `, `; Date: `, `; Scope: `, field order, separators) is enforced by the DFA.
- **Date is forced exactly.** The DFA hard-codes the current UTC date from `GuidanceInjector::current_utc_date()` at request setup, so the `Date:` field is a literal, not a pattern the model can get wrong. The constraint is per-request (request-scoped DFA state), so a long-lived server never serves a stale date.
- **Field values are free text.** The `Status` enum is *not* enforced (owner decision: case and exact wording do not matter); any text up to the next `; ` delimiter is accepted. Same for owner/author/scope.
- **Release after the header.** Once the header completes, the mask releases and the rest of the reply is unconstrained. The header is a prefix constraint, not a whole-response constraint; steady-state cost is zero.

### Integration

- New constraint mode alongside `StructuredConstraintSpec::Mode::{JsonObject, JsonSchema}` (e.g. `Mode::HeaderPrefix`), or a sibling `HeaderGrammar` implementing the same DFA interface `StructuredOutput::State` consumes. `StructuredOutput::State` is generalized to accept either.
- Wiring point: `http_server.cpp` where `greq.structured` is built (~line 2373). When a guidance set is loaded, attach the header constraint instead of (or in addition to) leaving enforcement post-hoc.
- **Always on when a guidance set is loaded.** No new CLI flag, no per-request opt-in.
- **Tool-call replies remain exempt**, matching current behavior: `record_guidance_verdict` already skips replies that carry tool calls, and the constraint likewise does not apply to them.
- Thinking-mode interaction is inherited from `StructuredOutput`: the constraint engages after the reasoning block closes, exactly as `response_format` today.

### Backstop

`GuidanceValidator` stays in place as a backstop and observability signal. With the constraint active it should never fire; any `guidance_validation_failed` count above zero while the constraint is active is a bug signal, not a user-facing event. The strict-mode replay loop (`kStreamReplayCap`) becomes dead weight for header compliance and can be retired in a follow-up (see ADR-008, which already deprecates `--strict-guidance`).

## Consequences

- **Positive:** header compliance becomes a decoding invariant instead of a post-hoc audit. No replay latency, no withheld replies, no validator regex drift (the current regex is unanchored and `.` crosses newlines; the DFA has neither problem).
- **Positive:** the date field becomes provably correct instead of model-generated.
- **Cost:** the DFA must be kept in sync with the header template. If the guidance set's header format changes, the DFA changes with it; a unit test should derive both from one source or assert they agree.
- **Cost:** `StructuredOutput::State` gains a second grammar flavor; the `State`/`JsonGrammar` coupling needs a small refactor (interface extraction) rather than a copy of the masking path.
- **Out of scope:** enforcing anything beyond the header scaffold (field semantics, status vocabulary). The DFA guarantees shape, not meaning.

## Alternatives considered

- **Post-hoc validation + retry (status quo hardened):** rejected — does not tell the model to correct itself; still post-hoc; replay latency.
- **Prefilled header skeleton:** rejected — the generation must come from the model; a prefilled skeleton is the server writing the header, not the model.
- **Hybrid (prefill + validator backstop):** rejected for the same reason as prefill.

## Implementation sketch (not yet done)

1. `HeaderGrammar`: DFA over the header template; `consume(state, bytes) -> next`, candidate/mask computation mirroring `JsonGrammar`'s cached-mask interface.
2. Generalize `StructuredOutput::State` to hold either grammar (small interface extraction; no behavior change for JSON mode).
3. `http_server.cpp`: when a guidance set is loaded and the request is not a tool-call continuation, attach the header constraint at the point `greq.structured` is built; date baked from `GuidanceInjector::current_utc_date()`.
4. Tests: DFA unit tests (accept/reject per field), end-to-end "header always valid under constraint" check, existing `guidance` validator tests unchanged as backstop.
