# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors
"""End-to-end tests for the xe-serve reply validator proxy.

Tests the proxy against the mock HTTP server (GPU-free, CI-safe). The mock
server's stub backend does not generate tokens, so these tests focus on the
proxy's HTTP handling and validation logic rather than real model output.

For real-model testing, see the manual verification section in VERIFICATION.md.
"""

import json
import subprocess
import time
import unittest
import urllib.request
import urllib.error
from pathlib import Path

ROOT = Path(__file__).parent.parent
MOCK_BINARY = ROOT / "build" / "http_mock_server"
PROXY_SCRIPT = ROOT / "proxy" / "proxy.py"


def start_mock_server(port: int) -> subprocess.Popen:
    """Start the mock HTTP server."""
    if not MOCK_BINARY.exists():
        # Build it.
        cmd = [
            "g++", "-std=c++20", "-O1", "-Wall", "-Wextra",
            f"-I{ROOT / 'src'}",
            str(ROOT / "tests" / "http_mock_server.cpp"),
            str(ROOT / "src" / "http_server.cpp"),
            str(ROOT / "src" / "tokenizer.cpp"),
            str(ROOT / "src" / "structured_output.cpp"),
            str(ROOT / "src" / "guidance.cpp"),
            "-o", str(MOCK_BINARY),
            "-lpthread", "-lcrypto",
        ]
        subprocess.run(cmd, check=True)

    proc = subprocess.Popen(
        [str(MOCK_BINARY), "--port", str(port)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    time.sleep(0.5)  # Give it time to start.
    return proc


def start_proxy(upstream_port: int, listen_port: int, on_fail: str = "header") -> subprocess.Popen:
    """Start the proxy."""
    proc = subprocess.Popen(
        [
            "python3", str(PROXY_SCRIPT),
            "--upstream", f"127.0.0.1:{upstream_port}",
            "--listen", f"127.0.0.1:{listen_port}",
            "--on-fail", on_fail,
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    time.sleep(0.5)  # Give it time to start.
    return proc


def post_json(url: str, data: dict) -> tuple[int, dict, dict]:
    """POST JSON and return (status, response_headers, response_body)."""
    req = urllib.request.Request(
        url,
        data=json.dumps(data).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req) as resp:
            body = resp.read()
            return resp.status, dict(resp.headers), json.loads(body) if body else {}
    except urllib.error.HTTPError as e:
        body = e.read()
        return e.code, dict(e.headers), json.loads(body) if body else {}


class TestProxyE2E(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mock_port = 18091
        cls.proxy_port = 18092
        cls.mock_proc = start_mock_server(cls.mock_port)
        cls.proxy_proc = start_proxy(cls.mock_port, cls.proxy_port)

    @classmethod
    def tearDownClass(cls):
        cls.proxy_proc.terminate()
        cls.mock_proc.terminate()
        cls.proxy_proc.wait(timeout=5)
        cls.mock_proc.wait(timeout=5)

    def test_proxy_forwards_request(self):
        """Test that the proxy forwards requests to upstream."""
        url = f"http://127.0.0.1:{self.proxy_port}/v1/chat/completions"
        data = {"model": "mock", "messages": [{"role": "user", "content": "test"}]}
        status, headers, body = post_json(url, data)
        # The mock server will return an error (no tokenizer), but the proxy
        # should forward it and attach the validation header.
        self.assertIn(status, [200, 400])
        self.assertIn("X-Guidance-Validation", headers)

    def test_proxy_handles_models_endpoint(self):
        """Test that the proxy forwards /v1/models."""
        url = f"http://127.0.0.1:{self.proxy_port}/v1/models"
        req = urllib.request.Request(url, method="GET")
        with urllib.request.urlopen(req) as resp:
            self.assertEqual(resp.status, 200)
            body = json.loads(resp.read())
            self.assertIn("data", body)

    def test_proxy_health_endpoint(self):
        """Test that the proxy forwards /health."""
        url = f"http://127.0.0.1:{self.proxy_port}/health"
        req = urllib.request.Request(url, method="GET")
        with urllib.request.urlopen(req) as resp:
            self.assertEqual(resp.status, 200)


if __name__ == "__main__":
    unittest.main()