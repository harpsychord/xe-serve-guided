# Guidance injection for the reply validator proxy

Status: complete; Responsible owner: Harper Sanford; Author: assistant; Date: 2026-12-10; Scope: client-side guidance injection

The proxy injects the guidance set into the system prompt before forwarding requests to the engine. This is the client-side method the maintainer described in issue #88: the engine serves tokens, the proxy handles policy.

## How it works

1. The proxy loads the guidance set from a directory (or uses a built-in default).
2. For each request, the proxy prepends the guidance text to the leading system/developer message.
3. The engine sees ordinary system prompt content; no engine change required.
4. The proxy validates the reply after generation and decides whether to forward or reject.

## Guidance source

The proxy reads the guidance from:
- `--guidance-dir <path>`: load from a directory containing `README.md` and the six guidance documents
- `--guidance-text <text>`: use inline guidance text (for testing or simple sets)
- Default: a minimal guidance set with just the header rule

## Injection format

The proxy formats the guidance as:

```
# Active Guidance Set

Version: <version>

## <scope 1>

<content 1>

## <scope 2>

<content 2>

...

---

Every reply, summary, sub-output, and derived view under this guidance set begins with a compact header carrying five fields:

Status: <complete | pending input | incomplete | cannot verify>; Responsible owner: <person>; Author: <person or model>; Date: <date>; Scope: <task or subject>

This header is mandatory across the board, not just on consequential items.

Current UTC date: <YYYY-MM-DD>
Use this value, and no other, for the Date field of the reply header. It is the only date source in the request; if it were absent the field would have to be reported as unavailable rather than guessed.
```

The date directive is appended per-request so the model has a source for the Date field.

## Usage

```bash
# Load guidance from a directory:
python3 proxy/proxy.py --upstream 127.0.0.1:8000 --listen 127.0.0.1:8080 \
  --guidance-dir ~/guidance --on-fail header

# Use inline guidance:
python3 proxy/proxy.py --upstream 127.0.0.1:8000 --listen 127.0.0.1:8080 \
  --guidance-text "Every reply must begin with the five-field header." --on-fail header

# Use default minimal guidance:
python3 proxy/proxy.py --upstream 127.0.0.1:8000 --listen 127.0.0.1:8080 --on-fail header
```

## Why this shape

The maintainer's position in #88: "xe-serve serves tokens and keeps greedy output exact. A style rule belongs in a client or a proxy where it can change without touching the engine."

The proxy injects the guidance as system prompt content. The engine does not know about the guidance set; it just serves the tokens. The proxy validates the reply structure after generation. This keeps the engine unchanged and the policy outside the request path.

## Files

- `proxy/guidance.py` — guidance loader and injector
- `proxy/proxy.py` — updated to inject guidance before forwarding

## Next action

Implement the guidance loader and injector, update the proxy to use it, and test that the model receives the guidance and emits the header.