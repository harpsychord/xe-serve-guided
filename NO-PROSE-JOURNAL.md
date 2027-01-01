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
