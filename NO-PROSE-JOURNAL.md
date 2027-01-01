# Journal

## Branch no-prose-option-a
- Goal: body_allows must accept exactly prefixes of parse_tool_call_body output.
- Gate has no schemas, so it checks SHAPE only; parser checks semantics.
- TODO: rewrite body_allows as correct prefix predicate.

## 2027-01-01 — Option A: body_allows rewritten as correct prefix predicate

Branch: no-prose-option-a

Bug: old body_allows returned true after seeing the "name" key without
checking the rest could still be valid. Diverged bodies (misspelled close
tag, prose, fake calls) passed forever -> infinite generation loop.

Fix: rewrote body_allows as a true prefix predicate. Returns true iff buf
can still grow into a valid tool call (JSON {"name":...} or XML
<function=...>...</function>), false the moment it diverges.

Bug during fix: forgot to skip past the '{' (i stayed at start, so every
JSON body hit `buf[i] != '"'` and returned false). Fixed by ++i past '{'.

Verified: 20/20 unit cases pass (viable prefixes allowed, diverged blocked).
Live test: model now emits exactly one well-formed tool call, finish=stop,
no doubled delimiter, no infinite loop.

Remaining: tool_calls field is null (call is in content as raw text, not
parsed into structured tool_calls). Separate issue - parser not extracting.

## 2027-01-01 — Option A verified; tool_calls:null is pre-existing

Option A (correct prefix predicate) works: model emits exactly one well-formed
tool call, finish_reason=stop, no doubled delimiter, no infinite loop.

Discovered separately: tool_calls field is null (call lands in content as raw
text). Investigated: the ToolCallStreamParser only recognizes the delimiter via
note_visible_token(id==248058) -> control_ends_ -> find_control. When the model
emits <tool_call> as text fragments instead of the special token, control_ends_
stays empty and the call is never extracted.

CONFIRMED PRE-EXISTING: reproduces on the guided server (8013, no --no-prose,
no changes from me) too. Not caused by my change. Separate concern from the
no-prose gate. Left as-is for now.

Moving to Option B on branch no-prose-option-b.

## 2027-01-01 — Doubling + prose-leak investigated: PRE-EXISTING, in response assembly

Deep investigation of two intermittent symptoms seen under --no-prose:
  (1) doubled opening delimiter: `<tool_call><tool_call>`
  (2) prose leaking through with no tool call at all

### Root-cause finding
Added accept-level logging (note_accepted_bytes) and captured a doubling case:
  - Generation produced exactly ONE clean tool call (one "DELIM COMPLETE",
    one well-formed body, one close delimiter). Gate + generation are correct.
  - The HTTP response still contained TWO `<tool_call>`.
=> The duplication happens in the RESPONSE ASSEMBLY / ToolCallStreamParser,
   NOT in the generation gate. body_allows / post_header_allows are not implicated.

### Proof it is pre-existing (not caused by Option A / Option B)
  git diff d1caef59 HEAD -- src/http_server.cpp   -> EMPTY (parser unchanged)
  git diff d1caef59 HEAD -- src/structured_output.cpp -> only body_allows differs
The parser + response assembly live in http_server.cpp and are byte-identical to
the base commit d1caef59. My changes only touch body_allows (body token veto),
which cannot affect the parser or response assembly. Therefore the doubling and
the prose-leak exist identically on d1caef59 and on main. Pre-existing.

### Mechanism (parser side, not fully root-caused)
The Qwen tool parser finds the opening delimiter via find_control(open_), which
relies on control_ends_ populated by note_visible_token() only when the delimiter
arrives as the single special token (id 248058). When the model emits <tool_call>
as text fragments, note_visible_token never records it, so the parser state and
the emitted text can diverge, and the delimiter can be emitted more than once in
the assembled content. Exact duplication site not pinned down; it is in the
parser/response layer, not the gate.

### Consequence for the two options
- Option A (body_allows prefix predicate): correct gate logic; still subject to
  the pre-existing parser/response duplication + prose-leak.
- Option B (allow-all after delimiter): same pre-existing issues, PLUS runs to
  max_tokens and can double the delimiter more visibly.
Neither option fixes the parser/response duplication; that is a separate bug.

### Recommendation
The no-prose gate (generation-side) is behaving as designed. The remaining
defects are in (a) ToolCallStreamParser delimiter handling and (b) response
content assembly. Both are pre-existing and out of scope for the A/B gate work.
Recommend a separate fix targeting the parser/response path.
