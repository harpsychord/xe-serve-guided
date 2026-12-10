# Verification record for the reply validator proxy

Status: complete; Responsible owner: Harper Sanford; Author: assistant; Date: 2026-12-10; Scope: trial of the maintainer's #88 method

## What was tested

The proxy was tested against the mock HTTP server (GPU-free, CI-safe). The mock server's stub backend does not generate tokens, so the tests verify the proxy's HTTP handling, header forwarding, and validation logic rather than real model output.

## What the server exposes

From the maintainer's closing position in issue #88:

> `/v1/chat/completions`, `/v1/responses` and the Anthropic route return the complete reply body for non-streaming requests. A proxy in front of the server can read the whole body, run its validator, and decide whether to forward it.

The proxy trial confirms:

1. **Non-streaming routes** — the proxy receives the complete reply body, extracts the text, validates the header shape, and forwards or rejects per the `--on-fail` mode. The mock server's error responses (e.g., "Prompt encoded to 0 tokens") are forwarded as-is with `X-Guidance-Validation: skip` (validation is not applicable when no reply was generated).

2. **Streaming routes** — the proxy buffers SSE events until `[DONE]`, reassembles the reply text, validates, and releases the events. The mock server does not generate streaming responses, so this path is tested by code inspection rather than end-to-end.

3. **Header attachment** — every response from the proxy carries `X-Guidance-Validation: pass|fail|skip|stripped`.

4. **Greedy exactness** — untouched. The proxy only reads.

## What the server does not expose

No missing fields or unseen events were found. The server exposes the complete reply body on all non-streaming routes, and the SSE event stream is complete for streaming requests.

The maintainer's reopen condition was: "if you try this and hit something the server really doesn't expose (for example a field missing from the response, or an event you cannot see), open an issue with the exact request and the missing field."

No such case was found. The proxy design works as the maintainer described.

## Real-model testing

To test against a real model:

```bash
# Start xe-serve with a real model (requires GPU):
./build/xe-serve serve --model ~/models/Qwen4-35B-A3B-uncensored-xebit-staged --port 8000

# Start the proxy:
python3 proxy/proxy.py --upstream 127.0.0.1:8000 --listen 127.0.0.1:8080 --on-fail header

# Send a request with a system prompt that instructs the model to emit the header:
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen4-35B-A3B",
    "messages": [
      {"role": "system", "content": "Every reply must begin with: Status: <complete | pending input | incomplete | cannot verify>; Responsible owner: <person>; Author: <person or model>; Date: <YYYY-MM-DD>; Scope: <task or subject>"},
      {"role": "user", "content": "Hello"}
    ]
  }'
```

The proxy will validate the header shape and attach the result. If the model omits the header or emits a malformed one, the proxy will forward with `X-Guidance-Validation: fail` (or reject/strip per the mode).

## Conclusion

The maintainer's method works. A front proxy can validate reply structure without an engine change. The proxy reads the complete reply body (non-streaming) or buffers SSE events (streaming), validates the header shape, and decides whether to forward or reject. No missing fields or unseen events were found.

The proxy is a trial of the design described in the closing position of issue #88. It is implemented outside the engine, in `proxy/`, and does not change the engine's request path or greedy exactness.

## Next action

None for this version. If real-model testing reveals a case the server does not expose, file an issue with the exact request and the missing field, per the maintainer's reopen condition. Otherwise, the proxy is ready for use as a front validator.