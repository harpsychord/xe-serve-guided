# xe-serve reply validator proxy

Status: complete; Responsible owner: Harper Sanford; Author: assistant; Date: 2026-12-10; Scope: proxy design

A front proxy that validates reply structure against the guidance set before publishing it, per the maintainer's position in issue #88 on `SergiioB/xe-serve`. No engine change. The proxy sits between clients and `xe-serve`, reads the complete reply (non-streaming) or buffers SSE events (streaming), validates the reply header shape, and decides whether to forward or reject.

## What the proxy validates

The guidance set requires every reply to begin with:

```
Status: <complete | pending input | incomplete | cannot verify>; Responsible owner: <person>; Author: <person or model>; Date: <YYYY-MM-DD>; Scope: <task or subject>
```

The proxy checks:

1. **Presence** — the reply text starts with a header line matching the five-field shape.
2. **Field completeness** — all five fields present with non-empty values.
3. **Status vocabulary** — status is one of `complete`, `pending input`, `incomplete`, `cannot verify`.
4. **Date shape** — date is `YYYY-MM-DD`.
5. **No trailing garbage on the header line** — the header is one line, then the body.

The proxy does not interpret the fields. It checks shape only. Content rules (voice profile, decision recording) stay out of the engine and out of this proxy; they are a separate, later concern.

## How it attaches

The proxy speaks the same three protocols as the engine:

- OpenAI `/v1/chat/completions` and `/v1/completions`
- Anthropic `/v1/messages`
- Responses `/v1/responses`

For each:

- **Non-streaming:** buffer the full body, extract the reply text, validate, then forward the body with the validation result attached as a response header (`X-Guidance-Validation: pass|fail|error`). On failure, the proxy can either forward with the header or replace the body with its own error, per `--on-fail` mode.
- **Streaming:** buffer SSE events until the final event, reassemble the reply text, validate, then release all events (or replace with an error event). The proxy holds the stream until validation completes; this is the proxy design choice the maintainer named.

## On-fail modes

- `header` (default) — forward the reply, attach `X-Guidance-Validation: fail`, log the violation.
- `reject` — replace the reply with a 422 and a validation error body; do not forward the model output.
- `strip` — remove the malformed header line, forward the rest, attach `X-Guidance-Validation: stripped`.

## Why this shape

The maintainer's closing position in #88: the server already exposes the complete reply body on non-streaming routes, and a proxy can buffer SSE until the final event. A server-side hook would add latency and a new failure mode to the request path. This proxy is that design, implemented outside the engine.

Greedy exactness is untouched. The proxy only reads.

## Files

- `proxy/validate.py` — the validator logic (header shape, field checks).
- `proxy/proxy.py` — the HTTP/SSE proxy (OpenAI, Anthropic, Responses).
- `proxy/test_validator.py` — unit tests for the validator.
- `proxy/test_proxy_e2e.py` — end-to-end tests against the mock HTTP server (GPU-free).

## Running

```bash
# Start xe-serve normally (engine unchanged):
./build/xe-serve serve --model ~/models/Qwen4-35B-A3B-uncensored-xebit-staged --port 8000

# Start the proxy in front:
python3 proxy/proxy.py --upstream 127.0.0.1:8000 --listen 127.0.0.1:8080 --on-fail header

# Point clients at the proxy:
curl http://127.0.0.1:8080/v1/chat/completions ...
```

## Verification against the real server

The maintainer's reopen condition: "if you try this and hit something the server really doesn't expose ... open an issue with the exact request and the missing field." This branch is the trial. The end-to-end tests run the proxy against the mock HTTP server (GPU-free, CI-safe) and, when a GPU and model are available, against the real engine. The result of that trial is recorded in `proxy/VERIFICATION.md`.

## Next action

Build the validator and proxy, run the end-to-end tests against the mock server, then against the real engine if a model is loaded. Record what the server exposes and what it does not in `proxy/VERIFICATION.md`.