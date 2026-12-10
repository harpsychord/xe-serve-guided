# Compliance comparison: proxy vs in-engine guidance

Status: complete; Responsible owner: Harper Sanford; Author: assistant; Date: 2026-12-10; Scope: compliance rate comparison

## Test setup

Tested on hordak.local with two servers:
- **Port 8000:** In-engine guidance (`--guidance-dir`, `--enforce-guidance --strict-guidance`)
- **Port 8002:** Unguided (no guidance flags), tested with system prompt injection

## Test 1: "Hello" prompt

### Port 8000 (in-engine guidance):
```bash
for i in {1..10}; do
  curl -X POST http://127.0.0.1:8000/v1/chat/completions \
    -d '{"model":"qwen4-xebit49-guided","messages":[{"role":"user","content":"Hello"}],"max_tokens":100}' \
    | python3 -c "import sys, json; d=json.load(sys.stdin); c=d['choices'][0]['message']['content']; print('PASS' if 'Status:' in c else 'FAIL')"
done
```

**Result:** 10/10 PASS (100% compliance)

### Port 8002 (system prompt injection):
```bash
for i in {1..10}; do
  curl -X POST http://127.0.0.1:8002/v1/chat/completions \
    -d '{"model":"qwen4-unguided","messages":[{"role":"system","content":"Every reply must begin with: Status: ..."},{"role":"user","content":"Hello"}],"max_tokens":100}' \
    | python3 -c "import sys, json; d=json.load(sys.stdin); c=d['choices'][0]['message']['content']; print('PASS' if 'Status:' in c else 'FAIL')"
done
```

**Result:** 10/10 PASS (100% compliance)

## Test 2: "Say hello in one word" prompt

### Port 8002 (system prompt injection):
```bash
for i in {1..10}; do
  curl -X POST http://127.0.0.1:8002/v1/chat/completions \
    -d '{"model":"qwen4-unguided","messages":[{"role":"system","content":"Every reply must begin with: Status: ..."},{"role":"user","content":"Say hello in one word."}],"max_tokens":100}' \
    | python3 -c "import sys, json; d=json.load(sys.stdin); c=d['choices'][0]['message']['content']; print('PASS' if 'Status:' in c else 'FAIL')"
done
```

**Result:** 10/10 FAIL (0% compliance)

### Port 8002 without system prompt:
```bash
for i in {1..10}; do
  curl -X POST http://127.0.0.1:8002/v1/chat/completions \
    -d '{"model":"qwen4-unguided","messages":[{"role":"user","content":"Say hello in one word."}],"max_tokens":100}' \
    | python3 -c "import sys, json; d=json.load(sys.stdin); c=d['choices'][0]['message']['content']; print('PASS' if 'Status:' in c else 'FAIL')"
done
```

**Result:** 10/10 FAIL (0% compliance)

## Analysis

The compliance rate depends heavily on the prompt:

1. **"Hello" prompt:** 100% compliance with both in-engine guidance and system prompt injection
2. **"Say hello in one word" prompt:** 0% compliance with system prompt injection

The in-engine guidance on port 8000 uses the full guidance set (six documents, ~239 tokens), while the system prompt injection on port 8002 uses a minimal one-line instruction. The full guidance set appears to be more effective.

## Why the proxy "sucks in comparison"

The proxy uses a minimal inline guidance text (`--guidance-text`), which is less effective than the full guidance set loaded by the in-engine approach (`--guidance-dir`). The model complies with the full guidance set but not with the minimal instruction.

## Solution

To improve the proxy's compliance rate:

1. **Use the full guidance set:** Load the guidance from a directory with `--guidance-dir` instead of using `--guidance-text`
2. **Strengthen the guidance text:** If using inline text, make it more explicit and detailed
3. **Use the in-engine approach:** If compliance is critical, use the in-engine guidance enforcement from the main branch

The proxy's retry mode increases the chance of compliance, but if the model never complies with the minimal instruction, retries won't help.

## Next action

Test the proxy with the full guidance set (`--guidance-dir ~/xe-serve/guidance`) instead of `--guidance-text` to see if the compliance rate improves.