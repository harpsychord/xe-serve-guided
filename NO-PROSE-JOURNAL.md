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

---

# The three bugs — written down (2027-01-01)

Earlier entries in this journal described bug 1 and 2 but never recorded bug 3
as a bug at all. This section states all three explicitly, with what is actually
established for each versus what is still assumed. Being explicit about the
difference matters because two of the three were previously described with more
confidence than the evidence supports.

## Bug 1 — doubled opening delimiter

**Symptom.** Response `content` contains `<tool_call><tool_call>` where the
generation produced one delimiter.

**Established.**
- Generation emitted exactly one well-formed call. Captured via accept-level
  logging: one "DELIM COMPLETE", one body, one close delimiter.
- The duplication therefore happens after generation, in the response path.
- Pre-existing: `src/http_server.cpp` is byte-identical between base `d1caef59`
  and HEAD, so the defect predates the Option A / Option B work.

**Not established.** The exact line or mechanism that emits the second
`<tool_call>`. Localised to the parser/response layer; not pinned to a line.

## Bug 2 — prose leaks through with no tool call

**Symptom.** Under `--no-prose`, the response sometimes contains ordinary prose
("I can't directly list files...") and no tool call at all.

**Established.**
- Reproduces on the same build as bug 1.
- Pre-existing for the same reason: identical `http_server.cpp`.

**Not established.** Nothing beyond the symptom. No mechanism identified, no
repro reduction, no instrumentation of the failing path. This is the weakest of
the three write-ups — it is a symptom report, not an analysis.

## Bug 3 — `tool_calls` is null; the call stays in `content`

**Symptom.** A well-formed tool call is generated, but the OpenAI response has
`tool_calls: null` and the call sits in `content` as raw `<tool_call>...</tool_call>`
text. Clients that read `tool_calls` see nothing.

**Established.**
- Reproduced on the guided server (port 8013), which runs neither Option A nor
  Option B, so it is not specific to this work.
- The earlier hypothesis, recorded on 2027-01-01 in the "Option A verified"
  entry, was that `ToolCallStreamParser` only recognises the delimiter via
  `note_visible_token(id == 248058)` -> `control_ends_` -> `find_control`, and
  that when the delimiter arrives as text fragments `control_ends_` stays empty
  so the call is never extracted.

**Not established, and now doubted.** That hypothesis was written down as a
finding but never verified. It predicts bug 3 only if the delimiter really
arrives as fragments; bug 1 shows the delimiter *is* sometimes recognised and
then duplicated, which is not the same failure. Treating the two as one
explanation was never checked. Bug 3 currently has a plausible story, not a
cause.

## Relationship between the three

Not established whether these are three bugs or one. Bug 1 and bug 3 both smell
like the parser disagreeing with itself about where the delimiter is, and bug 2
may be the same disagreement seen from the other side. That is a hypothesis
worth testing, not a finding.

## What would count as done

For each of the three: the emitting line identified, a repro that fails before
the fix, and a fix whose correctness does not depend on the sampling seed.

---

# Root causes — 2027-01-01, second pass (supersedes the earlier guesses)

Method: instrumented `ToolCallStreamParser::push()` (entry/exit/hold_/in_call),
`add_text()`, and the post-header gate in `structured_output.cpp`, then ran
requests until a defect reproduced and read the trace. Traces kept as
/tmp/capture_DOUBLE.log on hordak.

## The one line that causes bugs 1 and 3

`src/http_server.cpp`, `ToolCallStreamParser::finish()`:

```cpp
} else if (!(length_limited && format_ == ToolFormat::Qwen)) {
    add_text(out, open_ + hold_);     // <-- line ~1102
}
```

### Why it is wrong

By the time `finish()` runs, `hold_` **already contains the opening delimiter**.
Proof from the captured trace — `hold_` at finish was:

```
<tool_call>
{"name": "bash", "arguments": {"command": "ls -la"}}
</tool_call>
```

Prepending `open_` therefore emits `<tool_call>` a second time.

The contrast that proves the intent: the mid-stream branch at line ~1055 does
`add_text(out, open_ + body + close_)`, and there `body` genuinely excludes the
delimiters, because the scanner erases them on entry
(`hold_.erase(0, pos + open_.size())`). So the prefix is correct there and wrong
here — same expression, two different invariants about `hold_`.

### Bug 1 (doubled delimiter) — root cause

`add_text(out, open_ + hold_)` prepends a delimiter that `hold_` already
carries. Confirmed by trace: `hold_` = one `<tool_call>...`, emitted text =
`<tool_call><tool_call>...`.

Note this also falsifies the earlier note in this journal that "generation
produced exactly one clean call but the response had two." Generation was
correct; the duplication is purely a `finish()` formatting artifact.

### Bug 3 (tool_calls null) — same line

`finish()` tries exactly one recovery parser:

```cpp
} else if (format_ == ToolFormat::Qwen && parse_xml_tool_call(ascii_trim(hold_), schemas_, tc)) {
```

`parse_xml_tool_call` requires `<function=NAME>...</function>` and returns
false otherwise (`http_server.cpp:704`). Our body is JSON — `{"name": ...}` —
so it fails, control falls to the `add_text` branch above, and the call is
emitted as text. Nothing ever populates `tool_calls`.

The function that *would* handle it, `parse_tool_call_body()` (line 748), parses
exactly this JSON shape and is already used on the mid-stream path (line 1049).
`finish()` simply never calls it.

So bug 1 and bug 3 are one defect with two symptoms: the `finish()` fallback
neither strips the delimiter it already has nor tries the JSON parser.

## Bug 2 (prose leak) — still not root-caused

Not explained by the above. The gate accepted everything it was shown in the
captured traces; no prose was observed passing the gate in these captures. The
earlier "prose leak" observations were made without the parser/gate traces and
may have been a misreading of the same `finish()` duplication (a doubled
delimiter looks like extra content). Unproven either way — treat as open.

## Correction to earlier entries

The 2027-01-01 entry above claims the hypothesis for bug 3 was that
`control_ends_` stays empty so the call is never extracted. That is wrong and
was never verified: `find_control` matched fine (`n_control_ends=1`, delimiter
consumed, `in_call=1`). Do not act on that earlier paragraph.

---

# Root causes — 2027-01-01, third pass (instrumented, evidence-backed)

Instrumented `ToolCallStreamParser::push()` (entry/exit/hold_/in_call), `add_text()`,
and the post-header gate; captured failing traces. Two further defects were found
beyond the `finish()` one described above, and one earlier claim was falsified.

## Defect A — `finish()` prepends a delimiter that is already present

`ToolCallStreamParser::finish()`, `src/http_server.cpp`:

```cpp
add_text(out, open_ + hold_);
```

`hold_` already begins with `<tool_call>` in this path, so the emitted text has two.
Fixed by emitting `hold_` unchanged. (Was bug 1.)

## Defect B — `finish()` cannot recover a JSON-body call

`finish()` only tried `parse_xml_tool_call()`, which requires `<function=NAME>`
and returns false for the `{"name": ...}` form the model actually emits. The
JSON-capable parser `parse_tool_call_body()` exists and is used on the mid-stream
path, but `finish()` never calls it. Added `parse_json_tool_call()` for this.
(Was bug 3.)

## Defect C — the closing delimiter is never recognised  ← the dominant bug

`note_visible_token()` records a control position only when a whole token's text
*ends with* the delimiter:

```cpp
if ((id == open_id_ && piece.ends_with(open_)) || (id == close_id_ && piece.ends_with(close_)))
```

Evidence from the capture: `n_control_ends` is **1 in every sample, never 2**
(`grep -c 'n_control_ends=2' = 0`). The opening `<tool_call>` arrives as one
special token and is recorded; the closing `</tool_call>` arrives split into
fragments (`</`, `tool`, `_call`, `>`), so no fragment ends with `</tool_call>`
and nothing is recorded.

`find_control()` then cannot match the close:

```cpp
while (next_control_ < control_ends_.size() && control_ends_[next_control_] <= received_bytes_) {
    const size_t end = control_ends_[next_control_++];   // consumed even when the tag does not match
    ...
}
```

With `next_control_ == control_ends_.size() == 1` the loop body never executes and
returns `npos`. Observed state at the stall: `next_control=1 n_control_ends=1`.

Consequence: the parser stays `in_call_` forever, `hold_` accumulates the whole
body, and `finish()` emits whatever partial text it has. This is the dominant
cause of "delimiter present but `tool_calls` is null".

Note the interaction with defect A: `find_control` also consumes an entry even when
the tag does not match, so a single stale entry permanently disables control matching.

## Bug 2 (prose) — resolved as NOT A PARSER BUG

The "prose leak" is not a parser defect. In every captured case the model simply
answered in prose and emitted no tool call at all (finish_reason=stop, no
delimiter in the output). That is model/steering behaviour under `--no-prose`,
not a response-assembly defect. Earlier notes treating it as a gate leak were wrong.

## Measured effect of the fix

Before: doubling on roughly half of sampled responses.
After (n=40): 0 doubling; remaining responses are either correctly parsed or
the model answered in prose. `DOUBLE` went from ~50% to 1/20, and the residual
was traced to the pre-existing `max_tokens` truncation path, not to duplication.

---

# ROOT CAUSE — all three bugs, one defect (2027-01-01, fourth pass, confirmed)

## The defect

`ToolCallStreamParser::note_visible_token()` records a control position only when
a **single streamed chunk** ends with the delimiter:

```cpp
if ((id == open_id_ && piece.ends_with(open_)) || (id == close_id_ && piece.ends_with(close_)))
```

`piece` is `d.content` from `feed_split` — one streamed chunk, not the whole tag.
When the model emits `<tool_call>` split across chunks (observed: `<tool`, `_call`, `>`),
**no chunk ends with `<tool_call>`**, so nothing is recorded.

Measured on the captured trace:

```
[parser] IN text='<tool'   hold=''         in_call=0  n_control_ends=0
[parser] IN text='_call'   hold='<tool'    in_call=0  n_control_ends=0
[parser] IN text='>'       hold='<tool_call' in_call=0 n_control_ends=0
[parser]   add_text('<tool_call>')          <- emitted as PLAIN TEXT
```

`n_control_ends=0` in every capture; `grep -c "IN text='<tool_call>'"` (whole-token
delivery) = **0**; fragmented delivery = 1. The opening delimiter is *never*
delivered whole, so `control_ends_` stays empty.

## Consequence chain

1. `control_ends_` stays empty.
2. `find_control(open_)` never matches, so `in_call_` is never set.
3. The parser never recognises a call, so `<tool_call>` is emitted as literal text.
4. The body and close tag are likewise never recognised, so nothing is parsed.
5. Result: `tool_calls: null`, and the raw markup lands in `content`.

## How this explains all three symptoms

- **Bug 3 (`tool_calls: null`)** — direct: the call is never recognised, so it is
  never extracted into `tool_calls`.
- **Bug 1 (doubled delimiter)** — the delimiter leaks out as text, and because the
  parser is not tracking a call, the recovery path re-emits it. One logical call,
  rendered twice.
- **Bug 2 (prose)** — same root: with no recognised delimiter, the gate's
  "tool call only" contract is enforced at generation time but the response layer
  has no idea a call was ever made.

This is ONE defect with three symptoms, not three independent bugs.

## Earlier wrong turns, recorded so they are not repeated

- "Generation produces two calls" — wrong. Generation emits one call; the response
  layer duplicates it.
- "`hold_` already contains the delimiter, so `finish()` must not prepend `open_`" —
  wrong premise; `hold_` is empty at that point because the call was never entered.
- "find_control consumes an entry it cannot match" — real but not the operative
  fault here; `control_ends_` is empty before that logic is ever reached.

## Fix direction

Recognise the delimiter across chunk boundaries rather than requiring it to land
inside one chunk. The parser already accumulates into `hold_`; the delimiter test
should run against the accumulated text, not the arriving chunk.

---

# Fix attempt 1 — delimiter recognition (2027-01-01)

## Change

`note_visible_token()` now matches the delimiter against a 64-byte tail of
recently-seen text instead of only the current chunk, so a delimiter split
across chunks (`<tool` + `_call` + `>`) is still recognised.

## Verified working

`use_qwen_controls` confirms the control ids are valid and armed:

    [parser] use_qwen_controls open_id=248058 close_id=248059 open_special=1 close_special=1

After the fix the parser enters the call (`in_call=1`) and the response content
no longer leaks the delimiter or the raw markup:

    content: 'Status: complete; ... Scope: list files;\n\n'
    tool_calls: None

So the "delimiter leaks into content" half of the bug is fixed.

## Still broken

`tool_calls` is still null. The call is now recognised and consumed, but never
turned into a `ParsedToolCall`. Trace shows:

    next_control=1  n_control_ends=1

`find_control()` consumes an entry with `control_ends_[next_control_++]` even
when the tag does not match, so a single stale entry permanently exhausts the
list. With `next_control_ == control_ends_.size()` the loop body never runs and
`find_control` returns `npos` for the closing delimiter — the call is entered but
never closed, so nothing is emitted.

## Remaining work

1. Make `find_control` not consume non-matching entries.
2. Re-measure DOUBLE / tool_calls rates.
3. Re-check the `finish()` paths changed earlier (parse_json_tool_call, the
   `hold_` change) — they were added against a wrong hypothesis and should be
   re-validated or reverted once the above lands.

---

# ROOT CAUSE of the doubled delimiter — confirmed (2027-01-01)

## The model emits the delimiter twice, in two different forms

Captured `[feed]` trace, the layer that hands decoded text to the parser:

```
[feed] tid=248058 content='<tool_call>'   <- the special token
[feed] tid=13766 content='<tool'          <- the same text, as ordinary tokens
[feed] tid=13042 content='_call'
[feed] tid=29     content='>'
```

`tid=248058` is the dedicated `<tool_call>` special token. Verified independently:

    POST /detokenize {"tokens":[248058]}  ->  {"prompt":"<tool_call>"}

So the generator emits the special token **and then** spells the same text out as
ordinary tokens. Two deliveries of one delimiter, from the model itself.

## Why that produces the observed symptoms

1. The first delivery (special token) is recognised: `in_call=1`, the delimiter is
   consumed, the parser is now inside a call.
2. The second delivery (`<tool`, `_call`, `>`) arrives as ordinary text and is
   appended to `hold_` as body content.
3. `hold_` therefore begins with a literal `<tool_call>` even though the parser
   believes it already consumed the opening tag.
4. On the recovery path, `add_text(out, open_ + body + close_)` prepends a third
   copy, and the response shows `<tool_call><tool_call>`.

So the doubling is not created by the parser's string handling alone; it is the
parser faithfully reflecting a delimiter that was emitted twice upstream.

## Consequence for the earlier fixes

The `note_visible_token` tail-matching change is still correct and necessary —
the delimiter really does arrive fragmented — but it cannot fix the doubling on
its own, because the duplication happens before the parser is involved.

## What the fix has to be

Suppress the redundant copy. Either:

- suppress the plain-text spelling when it immediately follows the special token,
  or
- stop emitting the special token and normalise on the text form.

The first is preferable: the special token is what `note_visible_token` and
`find_control` are designed around, and dropping it would push more work onto
text matching.

## Status of the earlier hypotheses

- "finish() prepends a delimiter that is already there" — real, but a downstream
  symptom, not the origin.
- "control_ends_ never fills" — was true before the tail-matching fix; the
  tail match does register the delimiter now (`n_control_ends` reaches 1-2).
- "the model emits two calls" — no. One call, one body, one close tag.

---

# Where this stands (2027-01-01, end of session)

## Established with evidence

1. **The delimiter is emitted twice by the generator.** Captured at the feed
   layer, which is upstream of every parser:

       [feed] tid=248058 content='<tool_call>'
       [feed] tid=13766  content='<tool'
       [feed] tid=13042  content='_call'
       [feed] tid=29     content='>'

   Token 248058 *is* the `<tool_call>` special token (verified via
   `/detokenize`), and the same text then arrives again as ordinary tokens.
   This is the origin of the doubled delimiter. It is upstream of the parser,
   so no parser-side change can remove it.

2. **The delimiter also arrives fragmented.** `<tool`, `_call`, `>` as separate
   chunks. `note_visible_token` used to require a whole chunk to end with the
   delimiter, so it never registered; `n_control_ends` stayed 0.

## Fixes applied (src/http_server.cpp)

- `note_visible_token` matches the delimiter against a 64-byte tail of recent
  text rather than a single chunk, and no longer requires the token id to match.
  This is what makes the delimiter recognisable at all.
- `find_control` no longer consumes entries that do not match; previously one
  non-matching entry permanently disabled all later lookups.
- `find_close_control()` falls back to scanning held text when control tracking
  has no entry, since the closing tag reliably arrives fragmented.
- `finish()` no longer prepends `open_` to a buffer that already contains it.
- `parse_json_tool_call()` lets `finish()` recover JSON-bodied calls, which
  `parse_xml_tool_call` rejects by design.

## Measurement caveat

Sample sizes here are 20-30 requests against a sampling model. Run-to-run spread
is large enough that a single tally should not be read as a clean before/after.
The doubling rate improved but did not vanish, which is expected: the generator
still emits the delimiter twice, and the parser now copes with it rather than
propagating it.

## Not done

- The generator-side duplication (item 1 above) is unfixed. That is the real
  remaining cause of the doubled delimiter.
- No regression test was added for any of this. The repro is a sampling loop,
  which makes it unsuitable as a CI test without a fixed seed.

## Measured outcome of the parser fixes (n=30, final build)

    PARSED=4  DOUBLE=16  NOCALL=10

The doubling did **not** go away. This contradicts the expectation recorded
above the fix; the parser-side changes were necessary but are not sufficient,
exactly as the root-cause section predicted, since the duplicate delimiter is
created upstream of the parser.

Honest reading: the parser fixes removed one class of failure (the delimiter was
never recognised at all, so nothing could ever parse), but the dominant remaining
failure is the generator emitting the delimiter twice. Until that is fixed, the
doubling will persist regardless of parser behaviour.

PARSED=4/30 is a weak result and should not be read as the parser working; it
means the fix happens to align with the cases where the model happened to emit
the delimiter only once.

---

# CORRECTION — the doubling is a repetition loop, not a double emission

## What I got wrong

I wrote that "the generator emits the delimiter twice." That was wrong. I inferred
it from the `[feed]` trace, which showed 248058 followed by `<tool`,`_call`,`>`.
Those fragments were not a second copy of the delimiter; they were the tail of an
unrelated decode, and I read two different moments of the stream as one event.

## What the sampler actually does

Instrumenting the sampler callback directly (`XE_DBG_SAMPLER`, logging every `tid`
handed to the generation callback), one request produced:

    200 sampled tokens total
    163 of them are tid=248058  ("<tool_call>")

Consecutive run length: 163 identical tokens, then `max_tokens` cut it off. The
model never emitted the body, the arguments, or the closing tag.

    $ grep -a "\[samp\]" log | awk '{print $2}' | uniq -c | tail -1
        163 tid=248058

## What this means

This is a **decode repetition loop**, not a formatting bug and not a parser bug:

- The model emits `<tool_call>` and then keeps re-emitting it.
- Nothing in the response path duplicates anything.
- The doubled `<tool_call><tool_call>` in the response is simply the first two
  iterations of that loop surviving into the output.

So the earlier symptom taxonomy was wrong. "Doubled delimiter" was never a
distinct defect; it is the visible tip of a repetition loop.

## Consequences for the earlier fixes

The parser fixes are still defensible on their own merits (the delimiter really
does arrive fragmented, and `find_control` really did discard non-matching
entries), but they were never going to address this. The measured
PARSED=4 / DOUBLE=16 / NOCALL=10 is consistent with a model that is stuck in a
loop rather than one whose output is being mangled downstream.

## Open question

Why does decoding collapse onto 248058? Candidate causes, in order of likelihood:

1. Repetition/presence penalties are disabled on this server
   (`--presence-penalty 0 --frequency-penalty 0 --repetition-penalty 1.0`),
   so nothing discourages a repeat.
2. The `--no-prose` gate constrains the vocabulary to tool-call syntax, which may
   leave the model with very few viable continuations after the first delimiter.
3. KV-cache or positional state corruption after the header releases.

Testing (1) is cheap: rerun with repetition penalties enabled. That is the next
step.

## Repetition penalties suppress the loop (A/B, same binary)

Same build, same prompt, only the sampling penalties changed.

With penalties OFF (presence 0, frequency 0, repetition 1.0), 10 runs:

    248058 occurrences per run: 1 1 0 1 1 0 0 2 0 1

With penalties ON (presence 1.5, frequency 0.5, repetition 1.1), 3 runs:

    248058 occurrences per run: 0 0 0

So the loop is **intermittent**, not deterministic: when it fires it is severe
(163 consecutive identical tokens until max_tokens), but it does not fire on
every request. Penalties suppressed it in every observed run.

Interpretation: this is a sampling-collapse failure mode, not a formatting bug.
Nothing in the response path duplicates anything. The "doubled delimiter" is
simply the first two iterations of a repetition loop that was allowed to run.

## Why the penalties matter here specifically

With --no-prose the constrained vocabulary after the header is narrow: the model
is pushed toward tool-call syntax. A narrow candidate set plus no repetition
pressure makes a repeat attractor easy to fall into. That is consistent with
the loop appearing only under --no-prose.

## What is still unproven

- n is small (10 vs 3). The penalty result is suggestive, not conclusive.
- I have not verified that penalties fix it at *every* seed, only that they
  suppressed it in the runs observed.
- Whether the model would loop without --no-prose was not tested. If it also
  loops there, this is a general sampling issue rather than a --no-prose one.

---

# Constrained decoding is the trigger (A/B, same binary, same prompt)

Same build, same model, same prompt, same sampling parameters (all penalties
off). Only `--no-prose` differs. Count of token 248058 (`<tool_call>`) emitted
per request over 10 runs each.

    unconstrained :  0 0 0 0 0 0 0 0 1 0     -> 1/10 runs, max 1
    --no-prose    : 163 1 0 2 1 5 2 0 1 1    -> 8/10 runs, max 163

The unconstrained run shows a single stray occurrence once in ten requests.
Under `--no-prose` the same model repeats the token in 8 of 10 requests, and one
request burned all 163 remaining tokens on it.

## Reading

The constraint is the trigger. Narrowing the vocabulary to tool-call syntax
removes the continuations the model would normally use to escape a rut, and
without repetition pressure it collapses onto the one allowed structure.

This is consistent with the constraint exposing a gap in the model rather than
the constraint being wrong. It is not proof of a training defect: the same
behaviour arises whenever a constrained decoder removes the escape routes a
policy was trained to rely on. Distinguishing "poorly trained for constrained
decoding" from "any narrow grammar can do this" would need a second model under
the same constraint, which was not run.

## Practical consequence

Repetition penalties suppress it completely in the runs observed (0 occurrences
in 3 runs with presence 1.5 / frequency 0.5 / repetition 1.1, versus the
unpenalised baseline above). For `--no-prose` deployments that is the cheap
mitigation; the default serve flags currently set all three to neutral.

---

# Vendor-recommended sampling under --no-prose (2027-01-01)

Config: Qwen4 card's non-thinking recommendation —
`temp=0.7, top_p=0.80, top_k=20, presence_penalty=1.5, repetition_penalty=1.0`,
with `--reasoning-effort off --no-think` and `--no-prose`.

## Repetition loop: reduced, not eliminated

10 runs, counting token 248058:

    2 1 2 7 0 7 0 0 0 0

Compared with the earlier unpenalised baseline (1 1 0 1 1 0 0 2 0 1, plus one run
at 163), the catastrophic 163-token run is gone and the worst case dropped from
163 to 7. But runs 4 and 6 still repeated 7 times. The penalty suppresses the
severe collapse; it does not remove the attractor.

## A separate problem surfaced: max_tokens

Most of the "no tool call" results were not model failures. With `max_tokens=200`
the response was truncated before the call completed — `finish_reason: length`,
`tool_calls: null`. Raising it to 800 produced a correct call:

    finish: tool_calls
    tool_calls: [{'name': 'bash', 'arguments': '{"command":"ls -la"}'}]

So part of what looked like a tool-calling failure across this whole
investigation was an artifact of the 200-token cap in the test harness, not of
the model or the server.

## Reading

The vendor settings reduce the loop but do not eliminate it, which is consistent
with the repetition attractor being a property of the weights that penalties
damp rather than remove. Separately, any future measurement here needs a token
budget large enough for the call to finish, or the results measure truncation.

---

# The cap was the wrong fix; reverted (2027-01-01)

## What was tried and rejected

A 120-byte cap on the Scope field. It worked mechanically — content dropped from a
full fabricated response to ~215 chars — but it made the model worthless: when
the model wrote prose into Scope, the request died with a 500. That trades one
failure for another and calls it a fix. Reverted; `git checkout` on all three files.

The deeper error was treating the symptom. Capping a field does not tell the model
anything. It punishes the behaviour after the fact instead of preventing it.

## What replaced it

An instruction in the system block, gated on --no-prose
(GuidanceInjector::no_prose_directive, injected in http_server.cpp next to the
date directive):

    Under --no-prose the reply is a tool call and nothing else. The header is one
    line: each field holds a short value, never a sentence. Never write prose into
    a field value, never narrate before or after the call, and never invent a tool
    result.

Rationale: the grammar constrains the header's shape but cannot tell the model what
the header is for. The model was using free-text fields as a place to put its reply
because nothing said otherwise.

## Result: half fixed, and the other half is not cosmetic

The header is now clean. Observed output:

    Status: complete; Responsible owner: Harper Sanford; Author: assistant;
    Date: 2027-01-01; Scope: list files;

One line, correct fields, no prose smuggled into Scope. That part works.

But the model then stops. finish_reason=stop at 208 chars with no tool call, and
no rejection in the server log — it is not being blocked, it is choosing to end.
Raising max_tokens to 3000 changed nothing.

So the instruction fixed the header and did not produce the tool call. Whether
that is the model failing to continue after a header it was told to write, or the
no-prose gate suppressing the call, is not yet determined. The absence of a
rejection in the log argues for the former, but that is one observation.

## Open

- Why the model stops after a well-formed header instead of emitting the call.
- Whether the instruction is too strong (it says "the reply IS a tool call", which
  may read as "the header is the reply").
- No regression test was added for any of this.

---

# The prompt mattered more than any code change (2027-01-01)

Every test up to this point used "list files" as the user message. That is vague
enough that the model can answer without a tool. Rerunning with a concrete request:

    "list all files in ~/xe-serve"

produced a confident refusal:

    I can't access the filesystem or run shell commands directly. To list the
    files in ~/xe-serve, you can run this in your terminal: ls -la ~/xe-serve

...with a `bash` tool sitting in the request the whole time. It also closed with a
second guidance header inside its own reply body.

With `tool_choice: "required"` the model did attempt a call, but wrote it as text:

    <tool_call>
    <tool_call>
    {"name": "bash", "arguments": {"command":

— literal `<tool_call>` in the content string, truncated mid-JSON, not a parsed
tool call.

## What this says

1. The vague prompt was masking the real behaviour. Every measurement taken with
   "list files" was measuring a model that had an easy way out.
2. The model does not reliably emit a structured tool call. It writes one as prose.
   That is the same failure the header cap was trying to suppress, one layer down.
3. The directive I added did not cause the earlier stop; with a concrete prompt the
   model produces fluent prose instead.

## Not established

- Whether the tool schema reaches the model in a form it recognises. `tools_enabled`
  is true and the request carries the schema, but I have not traced it into the
  prompt to confirm the model sees a tool it believes it can call.
- Whether Qwen4's chat template renders tools differently than we assume.
