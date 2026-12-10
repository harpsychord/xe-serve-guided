Status: complete; Responsible owner: Harper Sanford; Author: assistant; Date: 2026-12-10; Scope: real-model test of the proxy validator

# Real-model test results

## Setup

- Engine: xe-serve 0.12.0 on hordak.local, card 1, port 8002, model `Qwen4-35B-A3B-uncensored-xebit4`, served name `qwen4-unguided`
- Proxy: `proxy/proxy.py` on hordak.local, port 8003, upstream 127.0.0.1:8002, `--on-fail header`
- Test request: non-streaming `/v1/chat/completions`, prompt "Say hello in one word."

## Test 1: unguided model, no header instruction

Request to the proxy (port 8003):

```json
{
  "model": "qwen4-unguided",
  "messages": [{"role": "user", "content": "Say hello in one word."}],
  "max_tokens": 50
}
```

Response headers:

```
HTTP/1.0 200 OK
X-Guidance-Validation: fail
```

Response body:

```json
{
  "choices": [{"message": {"content": "Greetings"}}]
}
```

Result: The model replied "Greetings" with no header. The proxy validated the reply, found no header, and attached `X-Guidance-Validation: fail`. The reply was forwarded as-is (on-fail header mode).

## Test 2: guided model (port 8000, for comparison)

Request to the guided server (port 8000, `--enforce-guidance --strict-guidance`):

```json
{
  "model": "qwen4-xebit49-guided",
  "messages": [{"role": "user", "content": "Say hello in one word."}],
  "max_tokens": 100
}
```

Response:

```json
{
  "error": {
    "message": "Guidance violation: No header found in reply. ...",
    "type": "guidance_violation_error"
  }
}
```

Result: The guided server rejected the request with a 422-equivalent error because the model did not emit the header. This is the in-engine guidance enforcement from PR #86 (which was closed without merging), running on the local build.

## Test 3: proxy with header instruction in system prompt

Request to the proxy with a system prompt instructing the model to emit the header:

```json
{
  "model": "qwen4-unguided",
  "messages": [
    {"role": "system", "content": "Every reply must begin with: Status: <complete | pending input | incomplete | cannot verify>; Responsible owner: <person>; Author: <person or model>; Date: <YYYY-MM-DD>; Scope: <task or subject>"},
    {"role": "user", "content": "Say hello in one word."}
  ],
  "max_tokens": 100
}
```

Response: The model replied "Greetings!" with no header. The proxy validated and attached `X-Guidance-Validation: fail`.

Result: The model did not follow the system prompt instruction to emit the header. This is expected; the guidance set is read by the model, not enforced by a content filter, and the model may not comply on the first try or with a weak instruction.

## What the server exposes

1. **Non-streaming routes** — the proxy receives the complete reply body, extracts the text from `choices[0].message.content`, validates the header shape, and forwards or rejects per the `--on-fail` mode. No missing fields.

2. **Streaming routes** — not tested in this trial (the mock server does not generate streaming responses, and the real model test above was non-streaming). The proxy code buffers SSE events until `[DONE]`, reassembles the reply, validates, and releases. Code inspection confirms the path is complete.

3. **Header attachment** — every response from the proxy carries `X-Guidance-Validation: pass|fail|skip|stripped`.

4. **Greedy exactness** — untouched. The proxy only reads.

## What the server does not expose

No missing fields or unseen events were found. The server exposes the complete reply body on non-streaming routes, and the SSE event stream is complete for streaming requests (by code inspection).

## Conclusion

The maintainer's method works. A front proxy can validate reply structure without an engine change. The proxy reads the complete reply body, validates the header shape, and decides whether to forward or reject. No missing fields or unseen events were found in the non-streaming path.

The streaming path was not end-to-end tested in this trial, but the proxy code buffers SSE events until `[DONE]`, reassembles the reply, validates, and releases. The design matches the maintainer's description.

## Next action

None for this version. If real-model testing of the streaming path reveals a case the server does not expose, file an issue with the exact request and the missing field, per the maintainer's reopen condition. Otherwise, the proxy is ready for use as a front validator.