# Deprecate `--strict-guidance`

Record status: accepted (decision made by the owner; this record documents it)
Responsible person: Harper Sanford
Created: 2026-12-11
Last updated: 2026-12-11
Decision domain: guidance enforcement behaviour in `xe-serve`

## Decision

`--strict-guidance` (the refuse/withhold mode of guidance enforcement) is
deprecated as of 2026-12-11. Guidance hooks are judged on real task replies,
not on short conversational phrases; withholding a reply over a missing header
was rejected as behaviour for this deployment.

## What this changes and what it does not

- The decision changes policy, not code. `--strict-guidance` still exists in
  the tree: the buffered hold-back and retraction path in `src/main.cpp`, the
  refusal branch in `src/http_server.cpp`, the replay counter in
  `/metrics`, and `tests/test_tool_call_header_check.cpp` all still ship.
  Removing them is a separate, unstarted task.
- `--enforce-guidance` (validate, record, serve) and
  `--guidance-serve-on-violation` are unaffected and remain the supported
  behaviours.
- The running server on hordak runs with `--enforce-guidance` only; no
  restart or flag change is required to apply this decision.

## Evidence and unresolved points

- Decision source: owner statement in conversation, 2026-12-11 ("Strict mode
  is now considered deprecated"). No further evidence was checked; the
  deprecation rests on the owner's judgement of the behaviour, not on a
  measured failure rate.
- Unresolved: whether and when to remove the strict-mode code path.
  Resolution condition: a new decision record scoped to the removal,
  authorised by the owner.
- `docs/GUIDANCE-OPERATIONS.md` still documents strict mode as an active
  behaviour. Until that document is updated under its own authorisation, it
  describes code that exists, not behaviour that is endorsed.

## Next action

None required to apply this decision. A removal task and a doc update for
`GUIDANCE-OPERATIONS.md` remain candidates for a future authorised change.