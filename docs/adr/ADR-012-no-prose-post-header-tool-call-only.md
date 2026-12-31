# ADR-012: Post-Header Tool-Call-Only Enforcement (`--no-prose`)

- **Status:** Proposed
- **Date:** 2026-12-31
- **Scope:** Post-header decoding for guidance-constrained replies; `HeaderGrammar` release semantics; `StructuredOutput` masking path; new `--no-prose` CLI flag.
- **Supersedes:** nothing. Builds directly on ADR-009 (header-constrained decoding). Complements ADR-008 (deprecation of `--strict-guidance`).
- **Related:** ADR-009 (header enforcement), ADR-010 (forbidden-substring constraints).

## Context

ADR-009 made the reply header a decoding-time invariant: a `HeaderGrammar` DFA forces the five-field header (`Status / Responsible owner / Author / Date / Scope`) byte-for-byte, then **releases** — once the header line completes, the grammar enters an absorbing released state and "the rest of the reply is unconstrained" (ADR-009, *Release after the header*).

That release is correct for chat replies, where free prose is the point. But for a class of agentic / tool-driven requests the desired contract is stronger: after the header, the model should emit **only** tool calls — no prose, no narration, no reasoning-as-text, nothing that is not a literal tool call. Today there is no way to express that; the released state admits arbitrary bytes.

We want an opt-in mode, `--no-prose`, that tightens the released state from "everything allowed" to "only a literal tool call is allowed." Anything else the model emits after the header is rejected.

### Why not a new DFA state machine

The released state is already absorbing inside `HeaderGrammar`. The enforcement belongs one layer up, in the structured-output layer that already asks `is_released()` per step. Those sites currently read "released ⇒ allow everything." `--no-prose` flips exactly that predicate. No new DFA states are required.

### Why not a token mask (found during implementation)

The first design assumed the enforcement could ride the existing mask machinery: restrict the allowed-token set to tokens that begin the tool-call delimiter, reusing `header_allowed_tokens()` and the GPU bitmask path. Implementation showed this cannot work as drawn:

- **Tool-call delimiters are special tokens** (`<|tool_call>`, `<tool_call>`, `<|call>`, …). `StructuredVocabulary` explicitly skips special tokens when building its byte trie (`structured_output.cpp`, `StructuredVocabulary` ctor: `if (tok.is_special_token(i)) { non_string_body_ids.push_back(i); continue; }`). The trie-based `header_allowed_tokens()` therefore *cannot represent* the delimiter tokens at all — they are invisible to it.
- Consequently the enforcement is a **token-ID-level gate**, not a logit mask: a prefix tracker in `HeaderState` (`tool_open` + `tool_match`) that admits a token only when its decoded bytes are a prefix of the family's literal tool-call opening delimiter, and latches once the delimiter has been seen (the call body is then unconstrained).
- The gate is consulted at the three points where a post-release token is decided: the CPU `mask()` path, the GPU bitmask path (`prepare_gpu_bitmask`), and `accept()` as the fail-closed backstop.

This also means the ADR-009-era assumption "released ⇒ passthrough" in `prepare_gpu_bitmask` cannot stay a passthrough under `--no-prose`; it must build a real bitmask (or force a single token) for the post-header window.

## Decision

Add an opt-in `--no-prose` flag. When set **and** a guidance header constraint is active, the reply is constrained so that:

1. The header is enforced exactly as in ADR-009 (unchanged).
2. After the header is released, the **only** admissible continuation is a literal tool call. Free prose, narration, reasoning-as-text, or any non-tool-call token is rejected at decode time.
3. If, at any post-header step, no legal tool-call token exists (the mask is empty), the request **fails closed** — it does not fall back to prose. This matches the repository's fail-closed invariant.

### Mechanism

- **No change to `HeaderGrammar`.** The DFA and its absorbing released state are unchanged; `is_released()` keeps returning true. The enforcement is external to the grammar.
- **Token-level gate, not a logit mask.** Because the delimiters are special tokens absent from the structured vocabulary (see *Why not a token mask* above), the enforcement is a prefix tracker in `HeaderState`: `tool_open` (the family's literal opening delimiter) plus `tool_match` (bytes of the delimiter matched so far; `-1` = delimiter complete, body unconstrained). A token is admissible post-release iff its raw bytes are a prefix of `tool_open`; after the delimiter completes, everything is admissible (the call body is the model's).
- **Delimiter source.** The opening delimiter is family-specific and already defined by the engine: new shared header `src/tool_call_format.hpp` maps model family → literal opening delimiter (`<tool_call>`, `<|tool_call>`, `<|call>`, `[TOOL_CALLS]`, the DSML opener, …), derived from the same family table `http_server.cpp` uses for parsing. `MuseAtem` has no single literal opener and is therefore unsupported under `--no-prose` (fail closed).
- **CLI plumbing:** `--no-prose` parsed in `main.cpp`'s arg loop, handed to the request path via the same global-state pattern `--enforce-guidance` uses, then read when the per-request constraint spec is built in `http_server.cpp`.

### Failure behavior

Fail closed. If the model reaches a post-header position where no tool-call token is legal, the request errors rather than degrading to prose. This is consistent with the repository's fail-closed bias (see AGENTS.md "Fail closed") and avoids silently emitting prose the caller asked to suppress. The same applies when the model family has no single literal opening delimiter (MuseAtem): `--no-prose` fails closed rather than silently degrading.

## Consequences

- **Positive:** callers that want strict tool-only behavior get a decoding guarantee instead of a prompt-request-the-model-to-shut-up. No post-hoc filtering, no replay.
- **Positive:** reuses the existing mask/filter machinery; no new DFA, no new grammar flavor. The change is localized to the released-state predicate and one CLI flag.
- **Cost:** an empty allowed-token mask is a hard failure mode. Callers must ensure the model can actually emit a tool call at the point it stops prose; a mis-set `--no-prose` on a prose-only request will fail the request rather than emit text. This is intended (fail closed) but must be documented so operators do not read it as a bug.
- **Cost:** `--no-prose` is only meaningful with a guidance/header constraint active. With no header constraint there is no "header" to follow, so the flag is a no-op (or should warn). Documented as requiring a guidance set.
- **Out of scope:** enforcing *which* tool is called or the tool-call schema (that remains the structured-output / tool-schema layer); this ADR only constrains *prose vs. tool-call*.

## Alternatives considered

- **Extend `HeaderGrammar` with a post-release tool-call sub-DFA:** rejected. The released state is already absorbing; adding tool-call states to the header DFA couples the header grammar to tool-call format and duplicates the masking path that already exists upstream.
- **Post-hoc filter (strip non-tool-call text after generation):** rejected. Same objection as ADR-009's post-hoc options — the model already emitted the prose; filtering after the fact is not enforcement and wastes the decode.
- **Prefill / force a tool-call token:** rejected. The tool call must be generated by the model, not injected by the server (same reasoning as ADR-009 rejecting prefilled skeletons).

## Implementation sketch (not yet done)

Traced against the existing `--enforce-guidance` path, which is the closest analog (same guidance subsystem, same request-scoped threading):

1. **Parse — `src/main.cpp`.** Add `bool no_prose = false;` beside the other guidance locals (~line 10752, next to `enforce_guidance` / `strict_guidance`); add `else if (a == "--no-prose") no_prose = true;` in the arg loop (~line 11084); add the help line next to `--enforce-guidance` (~line 10186). Note: `src/cli_config.hpp` is only a config-file→argv merge helper, not a flag declaration site; and `src/guidance.cpp:429` has a separate `GuidanceCliConfig` parser that does **not** need this flag (`--no-prose` is a decode-time constraint, not a validation rule).
2. **Handoff to the request path — `src/main.cpp` (~line 11406).** `--enforce-guidance` reaches the response path through a process-global (`GuidanceState::set_enforce`). Follow the same pattern for `--no-prose` (a small static / global) rather than threading it through every constructor.
3. **Per-request constraint build — `src/http_server.cpp` (~lines 2555–2563).** Where `greq.structured` is built for the header constraint (`Mode::HeaderPrefix` + `header_date`), set the new `no_prose` field on `StructuredConstraintSpec` from the global.
4. **Spec → state — `src/structured_output.hpp` / `.cpp`.** Add `no_prose` to `StructuredConstraintSpec` (next to `header_date`, hpp:46); carry it into `HeaderState` construction (~cpp:1547/1588).
5. **Mask enforcement — `structured_output.cpp` released-state sites (~1638 / 1741 / 1877 / 1891).** When `no_prose` and released, restrict the allowed-token set to the literal tool-call prefix instead of "allow all," reusing `gpu_sampler_filter.hpp` / `sampling_filter_json.hpp`. Empty mask ⇒ fail closed with a clear error. The allowed-token set is derived from the engine's existing tool-call delimiters (`gemma_tool_format.hpp`), not a new grammar.
6. **Tests:** (a) with `--no-prose`, a prose continuation after a valid header is rejected; (b) a literal tool call after the header is accepted; (c) empty-mask path fails closed; (d) without the flag, behavior is unchanged (ADR-009 semantics preserved).
7. **Docs:** `docs/CLI-REFERENCE.md` + CHANGELOG entry (user-visible flag).

## Resolved during drafting

- **Tool-call token set:** already defined by the engine. Each family's literal opening delimiter is fixed by its chat template (`gemma_tool_format.hpp` for Gemma; the family table mirrored in `http_server.cpp` for the rest). `src/tool_call_format.hpp` now exposes them as one shared mapping. No new format is introduced.
- **Thinking / reasoning blocks:** suppressed. They are prose. Under `--no-prose` a reasoning block after the header is rejected like any other non-tool-call output; the constraint engages once the header is released and admits only tool calls.

## Implementation findings (2026-12-31)

Found while implementing, and folded into the Decision above:

1. **Special tokens are invisible to the structured vocabulary.** `StructuredVocabulary` skips `is_special_token()` ids, and every tool-call opening delimiter is a special token. The original "restrict the mask to tokens that begin the delimiter" plan is unimplementable as stated; the gate is a token-ID-level prefix tracker instead (`HeaderState::tool_open` / `tool_match`, `post_header_allows()`, `note_accepted_bytes()`).
2. **The GPU bitmask path cannot stay Passthrough post-release.** `prepare_gpu_bitmask()` currently returns Passthrough when released; under `--no-prose` it must build a real bitmask (or `ForcedSingle`) for the post-header window, or the GPU path would bypass the constraint entirely.
3. **`accept()` is the fail-closed backstop.** `sample_structured_target()` calls `mask()` then `accept()`; the gate is enforced in both so a skipped or reordered mask cannot admit prose.
4. **Delimiter source of truth.** `src/tool_call_format.hpp` (new) maps family → opening delimiter, derived from the same family table `http_server.cpp`'s `tool_format_for()` uses. `MuseAtem` has no literal opener and is unsupported (fail closed).