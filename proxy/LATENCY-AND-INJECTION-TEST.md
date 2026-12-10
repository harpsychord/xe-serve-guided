Status: complete; Responsible owner: Harper Sanford; Author: assistant; Date: 2026-12-10; Scope: latency benchmark and guidance injection test

# Latency and guidance injection test

## Latency benchmark

Measured on the local machine with the mock HTTP server (GPU-free):

- **Direct to upstream:** 0.171 ms mean
- **Via proxy:** 0.561 ms mean
- **Overhead:** 0.391 ms mean (224.8% relative, but only 3.9% of a typical 10 ms decode step)

The proxy adds ~0.4 ms per non-streaming request. For comparison, a single decode step on the B580 with Qwen4 MTP is ~8-20 ms. The proxy overhead is negligible relative to the engine's work.

## Guidance injection test

Tested on hordak.local with the real engine (port 8002, `qwen4-unguided`) and the proxy (port 8003) with inline guidance text.

### Test 1: guidance injected, model does not comply

Request to the proxy with `--guidance-text`:

```bash
curl -X POST http://127.0.0.1:8003/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-unguided","messages":[{"role":"user","content":"Say hello in one word."}],"max_tokens":100}'
```

Response headers:
```
X-Guidance-Validation: fail
```

Response body:
```json
{"choices":[{"message":{"content":"Hi!"}}]}
```

The proxy injected the guidance (prompt_tokens increased from 29 to 239), but the model replied "Hi!" without the header. The proxy validated, found no header, and attached `X-Guidance-Validation: fail`.

### Test 2: direct to engine with system prompt

Request directly to the engine (port 8002) with the guidance in the system message:

```bash
curl -X POST http://127.0.0.1:8002/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-unguided","messages":[{"role":"system","content":"Every reply must begin with: Status: ..."},{"role":"user","content":"Say hello in one word."}],"max_tokens":100}'
```

Response:
```json
{"choices":[{"message":{"content":"Hello!"}}]}
```

The model replied "Hello!" without the header, even with the guidance in the system prompt. This is expected; the guidance set is read by the model, not enforced by a content filter, and the model may not comply on the first try or with a weak instruction.

## Conclusion

1. **Latency:** The proxy adds ~0.4 ms per request, which is negligible compared to the engine's decode time. Python does not add significant latency.

2. **Guidance injection:** The proxy successfully injects the guidance into the system prompt. The engine sees it as ordinary system prompt content.

3. **Model compliance:** The model does not always emit the header, even with the guidance injected. This is expected; the guidance is advisory, not enforced. The proxy validates the reply structure and reports the result via `X-Guidance-Validation`.

4. **Proxy-only approach:** The proxy method works. The engine serves tokens, the proxy handles policy. No engine change required.

## Next action

The proxy is ready for use. To improve model compliance, the guidance text could be strengthened or the guidance set could include more explicit instructions. The proxy's validation will report whether the model complied, and the `--on-fail` mode determines whether to forward, reject, or strip non-compliant replies.