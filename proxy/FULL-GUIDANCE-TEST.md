# Proxy with full guidance set: test results

Status: complete; Responsible owner: Harper Sanford; Author: assistant; Date: 2026-12-10; Scope: proxy compliance with full guidance

## Setup

Tested the proxy with the full guidance set (`--guidance-dir ~/xe-serve/guidance`) on hordak.local:

- **Engine:** port 8002, model `Qwen4-35B-A3B-uncensored-xebit4`, no guidance flags
- **Proxy:** port 8003, upstream 127.0.0.1:8002, `--guidance-dir ~/xe-serve/guidance --max-retries 2`

## Test 1: "Say hello in one word" prompt

```bash
for i in {1..10}; do
  curl -X POST http://127.0.0.1:8003/v1/chat/completions \
    -d '{"model":"qwen4-uncensored-guided","messages":[{"role":"user","content":"Say hello in one word."}],"max_tokens":100}' \
    | python3 -c "import sys, json; d=json.load(sys.stdin); c=d['choices'][0]['message']['content']; print('PASS' if 'Status:' in c else 'FAIL')"
done
```

**Result:** 0/10 PASS (0% compliance)

The proxy injected the full guidance set (prompt_tokens: 6316), but the model replied "Hi." without the header on all 10 attempts. Retries did not help.

## Test 2: "Hello" prompt

```bash
for i in {1..10}; do
  curl -X POST http://127.0.0.1:8003/v1/chat/completions \
    -d '{"model":"qwen4-uncensored-guided","messages":[{"role":"user","content":"Hello"}],"max_tokens":100}' \
    | python3 -c "import sys, json; d=json.load(sys.stdin); c=d['choices'][0]['message']['content']; print('PASS' if 'Status:' in c else 'FAIL')"
done
```

**Result:** 8/10 PASS (80% compliance)

The proxy injected the full guidance set, and the model emitted the header on 8 out of 10 attempts. Retries helped: the proxy retried on failures and got compliant replies on subsequent attempts.

## Comparison with in-engine guidance

The in-engine guidance on port 8000 (with `--guidance-dir`, `--enforce-guidance --strict-guidance`) achieved 100% compliance on the "Hello" prompt. The proxy with the full guidance set achieved 80% compliance on the same prompt.

The difference: the in-engine guidance uses `--strict-guidance`, which refuses non-compliant replies with a 422 error. The proxy forwards non-compliant replies with `X-Guidance-Validation: fail` (on-fail header mode). The in-engine approach enforces compliance by rejecting non-compliant replies; the proxy enforces compliance by retrying.

## Why the proxy "sucks in comparison"

The proxy's compliance rate is lower than the in-engine approach because:

1. **The model's compliance is stochastic:** Even with the full guidance set, the model does not always emit the header.
2. **Retries help but do not guarantee compliance:** The proxy retries up to 2 times, but the model may not comply on any attempt.
3. **The in-engine approach enforces by rejection:** With `--strict-guidance`, non-compliant replies are rejected with a 422 error, so the client only sees compliant replies. The proxy forwards non-compliant replies (in header mode), so the client sees the model's actual compliance rate.

## Solution

To match the in-engine compliance rate, the proxy should use `--on-fail reject` instead of `--on-fail header`. This will reject non-compliant replies with a 422 error, so the client only sees compliant replies. The retry mode will still attempt to get compliant replies, but if retries fail, the proxy will reject instead of forwarding the non-compliant reply.

Alternatively, the proxy could use `--on-fail strip` to remove the malformed header and forward the rest of the reply, but this would still result in non-compliant replies.

## Next action

Test the proxy with `--on-fail reject` to see if the compliance rate improves. Update `start-guidance-proxy.sh` to use `--on-fail reject` if that is the desired behavior.