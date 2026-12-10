# Retry mode for enforcement

Status: complete; Responsible owner: Harper Sanford; Author: assistant; Date: 2026-12-10; Scope: retry mode implementation

## What was added

The proxy now supports retry mode via the `--max-retries` flag. When validation fails and retries are enabled, the proxy retries the request up to the maximum number of attempts.

## Usage

```bash
python3 proxy/proxy.py --upstream 127.0.0.1:8000 --listen 127.0.0.1:8080 \
  --max-retries 3
```

The proxy prints a message when retry mode is enabled:

```
Proxy listening on 127.0.0.1:8080, upstream 127.0.0.1:8000, on-fail header
Retry mode enabled (max 3 retries, skipped for tool calls)
```

## Behavior

1. The proxy forwards the request to the engine.
2. The engine generates a reply.
3. The proxy validates the reply.
4. If validation fails and retries remain:
   - The proxy retries the request with the same prompt.
   - The engine generates a new reply.
   - The proxy validates the new reply.
   - Repeat until validation succeeds or retries are exhausted.
5. The proxy forwards the final reply (compliant or best attempt).

## Tool calls

Retry mode is **skipped** for requests with tools. Tool calls should not be retried because:

1. Tool calls may have side effects (e.g., running a command, fetching data).
2. Tool calls may require deterministic behavior.
3. Retrying a tool call could cause unexpected behavior or duplicate actions.

The proxy detects tool calls by checking for the `tools` field in the request body. If `tools` is present and non-empty, the proxy does not retry, even if validation fails.

## Current limitations

1. **Same prompt on retry:** The proxy retries with the same prompt. A future enhancement could modify the prompt to emphasize the header requirement (e.g., append "Remember to include the five-field header at the start of your reply").

2. **No backoff:** The proxy retries immediately without backoff. For high-load scenarios, a future enhancement could add exponential backoff.

3. **Streaming requests:** Retry mode currently applies only to non-streaming requests. Streaming requests are validated and forwarded as-is, without retries.

## Streaming requests

Retry mode works for both streaming and non-streaming requests. For streaming requests, the proxy:

1. Buffers SSE events until `[DONE]`
2. Reassembles the reply text
3. Validates the reply
4. If validation fails and retries remain, retries the request
5. Forwards the final reply (compliant or best attempt)

Retry is skipped for streaming requests with tools.

## Testing

To test retry mode:

```bash
# Start the engine (plain upstream, no guidance flags):
./build/xe-serve serve --model ~/models/Qwen4-35B-A3B-XeBit4.9 --port 8000

# Start the proxy with retry mode:
python3 proxy/proxy.py --upstream 127.0.0.1:8000 --listen 127.0.0.1:8080 \
  --max-retries 3 --guidance-text "Every reply must begin with the five-field header."

# Send a request:
curl -X POST http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"...","messages":[{"role":"user","content":"Say hello in one word."}]}'
```

The proxy will retry up to 3 times if the model does not emit the header. The final reply (compliant or best attempt) is forwarded with the appropriate `X-Guidance-Validation` header.

## Next action

Test retry mode on hordak.local with the real engine. Measure the success rate and latency impact. Consider modifying the prompt on retry to improve compliance.