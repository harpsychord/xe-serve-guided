# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors
"""xe-serve reply validator proxy.

A front proxy that validates reply structure against the guidance set before
publishing it. No engine change. The proxy sits between clients and xe-serve,
reads the complete reply (non-streaming) or buffers SSE events (streaming),
validates the reply header shape, and decides whether to forward or reject.

Usage:
    python3 proxy.py --upstream 127.0.0.1:8000 --listen 127.0.0.1:8080 --on-fail header

Protocols supported:
- OpenAI /v1/chat/completions, /v1/completions
- Anthropic /v1/messages
- Responses /v1/responses

On-fail modes:
- header (default): forward the reply, attach X-Guidance-Validation: fail
- reject: replace with 422, do not forward
- strip: remove the malformed header, forward the rest, attach X-Guidance-Validation: stripped

Retry mode:
- --max-retries N: retry on validation failure up to N times (skipped for tool calls)
- Works for both streaming and non-streaming requests
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.request
import urllib.error
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Optional
from validate import validate_reply_header, strip_header, ValidationResult
from guidance import load_guidance, inject_guidance

# SSE event parsing helpers
SSE_DONE = "[DONE]"
SSE_DATA_PREFIX = "data: "


def parse_openai_response(body: bytes) -> tuple[str, bool]:
    """Extract reply text from an OpenAI non-streaming response.

    Returns (text, is_chat). is_chat distinguishes chat.completions from
    completions; both store text in choices[0].message.content or
    choices[0].text.
    """
    try:
        data = json.loads(body)
    except json.JSONDecodeError:
        return "", False

    if "choices" not in data or not data["choices"]:
        return "", False

    choice = data["choices"][0]
    if "message" in choice:
        # Chat completion
        content = choice["message"].get("content", "")
        return content or "", True
    elif "text" in choice:
        # Completion
        return choice["text"] or "", False
    return "", False


def parse_anthropic_response(body: bytes) -> str:
    """Extract reply text from an Anthropic non-streaming response."""
    try:
        data = json.loads(body)
    except json.JSONDecodeError:
        return ""

    if "content" not in data:
        return ""

    # Anthropic content is a list of blocks; text blocks have type="text".
    texts = []
    for block in data["content"]:
        if block.get("type") == "text":
            texts.append(block.get("text", ""))
    return "\n".join(texts)


def parse_responses_response(body: bytes) -> str:
    """Extract reply text from a Responses API non-streaming response."""
    try:
        data = json.loads(body)
    except json.JSONDecodeError:
        return ""

    # Responses API: output[0].content[0].text or output_text
    if "output_text" in data:
        return data["output_text"] or ""
    if "output" in data and data["output"]:
        output = data["output"]
        if isinstance(output, list) and output:
            first = output[0]
            if "content" in first and first["content"]:
                content = first["content"]
                if isinstance(content, list) and content:
                    return content[0].get("text", "")
    return ""


def extract_reply_text(path: str, body: bytes) -> tuple[str, str]:
    """Extract reply text based on the request path.

    Returns (text, protocol).
    """
    if "/chat/completions" in path or "/completions" in path:
        text, _ = parse_openai_response(body)
        return text, "openai"
    elif "/messages" in path:
        text = parse_anthropic_response(body)
        return text, "anthropic"
    elif "/responses" in path:
        text = parse_responses_response(body)
        return text, "responses"
    return "", "unknown"


def parse_sse_events(body: bytes) -> tuple[str, list[dict]]:
    """Parse SSE events from a streaming response body.

    Returns (reassembled_text, events). events is the list of parsed SSE events
    in order, so the proxy can re-emit them.
    """
    text = body.decode("utf-8", errors="replace")
    events = []
    current_event: dict[str, Any] = {}
    current_data: list[str] = []

    for line in text.splitlines():
        if line.startswith("event: "):
            if current_event:
                events.append(current_event)
            current_event = {"event": line[7:].strip()}
        elif line.startswith("data: "):
            current_data.append(line[6:])
        elif line.strip() == "":
            if current_data:
                current_event["data"] = "\n".join(current_data)
                events.append(current_event)
                current_event = {}
                current_data = []

    # Reassemble reply text from the events.
    reply_parts = []
    for event in events:
        data_str = event.get("data", "")
        if data_str == SSE_DONE:
            continue
        try:
            data = json.loads(data_str)
        except json.JSONDecodeError:
            continue

        # OpenAI streaming: choices[0].delta.content
        if "choices" in data and data["choices"]:
            delta = data["choices"][0].get("delta", {})
            if "content" in delta:
                reply_parts.append(delta["content"])

        # Anthropic streaming: content_block_delta with text
        elif event.get("event") == "content_block_delta":
            delta = data.get("delta", {})
            if delta.get("type") == "text_delta":
                reply_parts.append(delta.get("text", ""))

        # Responses API: output_text delta or response.output_text.delta
        elif "output_text" in data:
            reply_parts.append(data["output_text"])

    return "".join(reply_parts), events


class ProxyHandler(BaseHTTPRequestHandler):
    """HTTP request handler that proxies to upstream and validates replies."""

    upstream_host: str = "127.0.0.1"
    upstream_port: int = 8000
    on_fail: str = "header"  # header, reject, strip
    guidance_set = None  # Set by main()
    max_retries: int = 0  # Set by main()

    def log_message(self, format, *args):
        """Suppress default logging; use our own."""
        pass

    def do_GET(self):
        """Handle GET requests (e.g., /v1/models, /health)."""
        self.proxy_request("GET")

    def do_POST(self):
        """Handle POST requests (e.g., /v1/chat/completions)."""
        self.proxy_request("POST")

    def proxy_request(self, method: str):
        """Proxy a request to upstream, validate the reply, and respond."""
        # Read request body if present.
        content_length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(content_length) if content_length > 0 else b""

        # Inject guidance into chat completions requests.
        if method == "POST" and "/chat/completions" in self.path and body:
            try:
                data = json.loads(body)
                if "messages" in data and self.guidance_set:
                    data["messages"] = inject_guidance(data["messages"], self.guidance_set)
                    body = json.dumps(data).encode("utf-8")
            except (json.JSONDecodeError, KeyError):
                pass  # If parsing fails, forward as-is.

        # Check if this request has tools (tool calls should not be retried).
        has_tools = False
        if method == "POST" and "/chat/completions" in self.path and body:
            try:
                data = json.loads(body)
                has_tools = "tools" in data and data["tools"]
            except (json.JSONDecodeError, KeyError):
                pass

        # Retry loop for validation failures (only if no tools and retries enabled).
        retry_count = 0
        while True:
            # Build upstream request.
            url = f"http://{self.upstream_host}:{self.upstream_port}{self.path}"
            req = urllib.request.Request(url, data=body if body else None, method=method)

            # Copy headers, except Host.
            for key, value in self.headers.items():
                if key.lower() not in ("host", "content-length"):
                    req.add_header(key, value)

            # Forward the request.
            try:
                with urllib.request.urlopen(req) as resp:
                    status = resp.status
                    headers = dict(resp.headers)
                    resp_body = resp.read()
            except urllib.error.HTTPError as e:
                # Upstream returned an error; forward it as-is, but attach the validation header.
                self.send_response(e.code)
                for key, value in e.headers.items():
                    if key.lower() not in ("transfer-",):
                        self.send_header(key, value)
                # Even on error, attach a validation header (the reply was not generated,
                # so validation is not applicable; mark it as "error" or "skip").
                self.send_header("X-Guidance-Validation", "skip")
                self.end_headers()
                self.wfile.write(e.read())
                return
            except Exception as e:
                self.send_error(502, f"Upstream error: {e}")
                return

            # Check if this is a streaming request.
            is_streaming = "stream" in self.path or b'"stream":true' in body or b'"stream": true' in body

            if is_streaming:
                # Streaming: validate and decide whether to retry.
                text, events = parse_sse_events(resp_body)
                result = validate_reply_header(text)

                if result.ok or has_tools or self.max_retries <= 0:
                    # Validation passed, or tools are present, or retries disabled: handle normally.
                    self.handle_streaming_response(status, headers, resp_body, retry_count)
                    return

                # Validation failed and retries are enabled: retry.
                retry_count += 1
                if retry_count > self.max_retries:
                    # Retries exhausted: handle normally (will fail validation).
                    self.handle_streaming_response(status, headers, resp_body, retry_count)
                    return

                # Retry with the same prompt.
                # The body is already prepared with guidance injection.
                continue

            # Non-streaming: validate and decide whether to retry.
            text, protocol = extract_reply_text(self.path, resp_body)
            result = validate_reply_header(text)

            if result.ok or has_tools or self.max_retries <= 0:
                # Validation passed, or tools are present, or retries disabled: handle normally.
                self.handle_non_streaming_response(status, headers, resp_body)
                return

            # Validation failed and retries are enabled: retry.
            retry_count += 1
            if retry_count > self.max_retries:
                # Retries exhausted: handle normally (will fail validation).
                self.handle_non_streaming_response(status, headers, resp_body)
                return

            # TODO: Modify the prompt to emphasize the header requirement before retrying.
            # For now, retry with the same prompt.
            # The body is already prepared with guidance injection.
            pass

    def handle_non_streaming_response(self, status: int, headers: dict, body: bytes):
        """Handle a non-streaming response."""
        # Extract reply text.
        text, protocol = extract_reply_text(self.path, body)

        # Validate.
        result = validate_reply_header(text)

        # Decide what to do.
        if result.ok:
            validation_header = "pass"
            new_body = body
        else:
            validation_header = "fail"
            if self.on_fail == "reject":
                # Replace with a 422 error.
                self.send_response(422)
                self.send_header("Content-Type", "application/json")
                self.send_header("X-Guidance-Validation", "fail")
                error_body = {
                    "error": {
                        "message": f"Guidance validation failed: {result.reason}",
                        "type": "guidance_validation_error",
                        "validation": {
                            "verdict": result.verdict,
                            "reason": result.reason,
                            "header": result.header,
                        },
                    }
                }
                self.end_headers()
                self.wfile.write(json.dumps(error_body).encode("utf-8"))
                return
            elif self.on_fail == "strip":
                # Strip the header and forward the body.
                validation_header = "stripped"
                new_body = self.strip_header_from_response(body, protocol)
            else:
                # Forward as-is with the fail header.
                new_body = body

        # Forward the response.
        self.send_response(status)
        for key, value in headers.items():
            if key.lower() not in ("transfer-encoding", "content-length"):
                self.send_header(key, value)
        self.send_header("X-Guidance-Validation", validation_header)
        if new_body != body:
            self.send_header("Content-Length", str(len(new_body)))
        else:
            if "Content-Length" in headers:
                self.send_header("Content-Length", headers["Content-Length"])
        self.end_headers()
        self.wfile.write(new_body)

    def strip_header_from_response(self, body: bytes, protocol: str) -> bytes:
        """Remove the header from a non-streaming response body."""
        try:
            data = json.loads(body)
        except json.JSONDecodeError:
            return body

        # OpenAI chat completion
        if "choices" in data and data["choices"]:
            choice = data["choices"][0]
            if "message" in choice and "content" in choice["message"]:
                choice["message"]["content"] = strip_header(choice["message"]["content"])
            elif "text" in choice:
                choice["text"] = strip_header(choice["text"])
        # Anthropic
        elif "content" in data:
            for block in data["content"]:
                if block.get("type") == "text":
                    block["text"] = strip_header(block["text"])
        # Responses
        elif "output_text" in data:
            data["output_text"] = strip_header(data["output_text"])

        return json.dumps(data).encode("utf-8")

    def handle_streaming_response(self, status: int, headers: dict, body: bytes, retry_count: int = 0):
        """Handle a streaming response.

        Buffers all SSE events until [DONE], reassembles the reply, validates,
        then releases the events (or replaces with an error).

        Args:
            status: HTTP status code from upstream
            headers: Response headers from upstream
            body: SSE event stream body
            retry_count: Current retry attempt (0 = first attempt)
        """
        text, events = parse_sse_events(body)
        result = validate_reply_header(text)

        # Check if this request has tools (retry is skipped for tool calls).
        has_tools = False
        # We can't easily check the original request body here, so we'll pass it in.
        # For now, assume no tools (the caller should handle this).

        if result.ok:
            validation_header = "pass"
        else:
            validation_header = "fail"
            if self.on_fail == "reject":
                # Replace with an error event.
                self.send_response(200)  # SSE errors are in-band
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("X-Guidance-Validation", "fail")
                self.end_headers()
                error_event = {
                    "error": {
                        "message": f"Guidance validation failed: {result.reason}",
                        "type": "guidance_validation_error",
                    }
                }
                self.wfile.write(f"event: error\ndata: {json.dumps(error_event)}\n\n".encode("utf-8"))
                self.wfile.write(b"data: [DONE]\n\n")
                return

        # Forward the events.
        self.send_response(status)
        for key, value in headers.items():
            if key.lower() not in ("transfer-encoding", "content-length"):
                self.send_header(key, value)
        self.send_header("X-Guidance-Validation", validation_header)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        self.wfile.write(body)


def main():
    parser = argparse.ArgumentParser(description="xe-serve reply validator proxy")
    parser.add_argument("--upstream", required=True, help="Upstream host:port (e.g., 127.0.0.1:8000)")
    parser.add_argument("--listen", default="127.0.0.1:8080", help="Listen host:port (default: 127.0.0.1:8080)")
    parser.add_argument("--on-fail", choices=["header", "reject", "strip"], default="header",
                        help="Action on validation failure (default: header)")
    parser.add_argument("--guidance-dir", help="Directory containing guidance set (README.md + documents)")
    parser.add_argument("--guidance-text", help="Inline guidance text (overrides --guidance-dir)")
    parser.add_argument("--max-retries", type=int, default=0,
                        help="Maximum retries on validation failure (0 = no retries, default)")
    args = parser.parse_args()

    # Parse upstream.
    try:
        host, port = args.upstream.rsplit(":", 1)
        port = int(port)
    except ValueError:
        print(f"Error: invalid --upstream '{args.upstream}'", file=sys.stderr)
        sys.exit(1)

    # Parse listen.
    try:
        listen_host, listen_port = args.listen.rsplit(":", 1)
        listen_port = int(listen_port)
    except ValueError:
        print(f"Error: invalid --listen '{args.listen}'", file=sys.stderr)
        sys.exit(1)

    # Configure the handler.
    ProxyHandler.upstream_host = host
    ProxyHandler.upstream_port = port
    ProxyHandler.on_fail = args.on_fail
    ProxyHandler.max_retries = args.max_retries

    # Load guidance.
    ProxyHandler.guidance_set = load_guidance(
        guidance_dir=args.guidance_dir,
        guidance_text=args.guidance_text
    )

    # Start the server.
    server = ThreadingHTTPServer((listen_host, listen_port), ProxyHandler)
    print(f"Proxy listening on {listen_host}:{listen_port}, upstream {host}:{port}, on-fail {args.on_fail}")
    if args.max_retries > 0:
        print(f"Retry mode enabled (max {args.max_retries} retries, skipped for tool calls)")
    if args.guidance_dir:
        print(f"Guidance loaded from {args.guidance_dir}")
    elif args.guidance_text:
        print("Guidance loaded from inline text")
    else:
        print("Using default minimal guidance")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down.")
        server.shutdown()


if __name__ == "__main__":
    main()