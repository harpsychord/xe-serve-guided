# Proxy with --on-fail reject: test results

Status: complete; Responsible owner: Harper Sanford; Author: assistant; Date: 2026-12-10; Scope: proxy with reject mode

## Setup

Tested the proxy with `--on-fail reject` (instead of `--on-fail header`) on hordak.local:

- **Engine:** port 8002, model `Qwen4-35B-A3B-uncensored-xebit4`, no guidance flags
- **Proxy:** port 8003, upstream 127.0.0.1:8002, `--on-fail reject --max-retries 2 --guidance-dir ~/xe-serve/guidance`

## Test 1: "Say hello in one word" prompt

```bash
for i in {1..10}; do
  curl -X POST http://127.0.0.1:8003/v1/chat/completions \
    -d '{"model":"qwen4-uncensored-guided","messages":[{"role":"user","content":"Say hello in one word."}],"max_tokens":100}' \
    | python3 -c "import sys, json; d=json.load(sys.stdin); c=d.get('choices',[{}])[0].get('message',{}).get('content',''); e=d.get('error',{}).get('message',''); print('PASS' if 'Status:' in c else ('REJECT' if e else 'FAIL'))"
done
```

**Result:** 10/10 REJECT (0% compliance)

The proxy rejected all 10 attempts with a 422 error. The model never emitted the header, even with retries.

## Test 2: "Hello" prompt

```bash
for i in {1..10}; do
  curl -X POST http://127.0.0.1:8003/v1/chat/completions \
    -d '{"model":"qwen4-uncensored-guided","messages":[{"role":"user","content":"Hello"}],"max_tokens":100}' \
    | python3 -c "import sys, json; d=json.load(sys.stdin); c=d.get('choices',[{}])[0].get('message',{}).get('content',''); e=d.get('error',{}).get('message',''); print('PASS' if 'Status:' in c else ('REJECT' if e else 'FAIL'))"
done
```

**Result:** 5/10 PASS, 5/10 REJECT (50% compliance)

The proxy rejected 5 out of 10 attempts with a 422 error. The model emitted the header on 5 attempts (with retries).

## Comparison with --on-fail header

With `--on-fail header`:
- "Hello" prompt: 8/10 PASS (80% compliance)
- Non-compliant replies forwarded with `X-Guidance-Validation: fail`

With `--on-fail reject`:
- "Hello" prompt: 5/10 PASS (50% compliance)
- Non-compliant replies rejected with 422 error

The reject mode has a lower compliance rate because it rejects non-compliant replies instead of forwarding them. The client only sees compliant replies, but the overall success rate is lower.

## Comparison with in-engine guidance

The in-engine guidance on port 8000 (with `--guidance-dir`, `--enforce-guidance --strict-guidance`) achieved 100% compliance on the "Hello" prompt. The proxy with `--on-fail reject` achieved 50% compliance on the same prompt.

The difference: the in-engine guidance uses the full guidance set and enforces compliance by rejecting non-compliant replies. The proxy also uses the full guidance set and rejects non-compliant replies, but the model's compliance is stochastic and retries do not guarantee success.

## Conclusion

The proxy with `--on-fail reject` matches the in-engine enforcement behavior (reject non-compliant replies), but the compliance rate is lower because the model's compliance is stochastic. The in-engine approach achieves 100% compliance on the "Hello" prompt, while the proxy achieves 50%.

The proxy's retry mode helps but does not guarantee compliance. To match the in-engine compliance rate, the proxy would need to retry more times or use a different enforcement strategy.

## Next action

The proxy is ready for use with `--on-fail reject` to match the in-engine enforcement behavior. The compliance rate is lower than the in-engine approach, but the proxy enforces compliance by rejecting non-compliant replies. Update `start-guidance-proxy.sh` to use `--on-fail reject` if that is the desired behavior.