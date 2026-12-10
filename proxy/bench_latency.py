# SPDX-License-Identifier: Apache-2.0
"""Latency benchmark for the Python proxy overhead.

Measures the added latency of the proxy on a non-streaming request by
timing the proxy path vs. a direct path to a mock upstream.
"""
import json
import subprocess
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).parent.parent
MOCK = ROOT / "build" / "http_mock_server"
PROXY = Path(__file__).parent / "proxy.py"

N = 200
PAYLOAD = json.dumps({"model": "mock", "messages": [{"role": "user", "content": "test"}]}).encode()


def time_url(url: str, n: int) -> float:
    """Return mean round-trip ms for n POSTs."""
    times = []
    for _ in range(n):
        req = urllib.request.Request(url, data=PAYLOAD, headers={"Content-Type": "application/json"}, method="POST")
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req) as resp:
                resp.read()
        except Exception:
            pass
        times.append((time.perf_counter() - t0) * 1000)
    times.sort()
    # Drop the two slowest and two fastest to reduce noise.
    trimmed = times[2:-2]
    return sum(trimmed) / len(trimmed)


def main():
    if not MOCK.exists():
        print("mock server not built; run tests first", flush=True)
        return 1

    mock = subprocess.Popen([str(MOCK), "--port", "18095"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    proxy = subprocess.Popen(
        ["python3", str(PROXY), "--upstream", "127.0.0.1:18095", "--listen", "127.0.0.1:18096", "--on-fail", "header"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    time.sleep(1.0)
    try:
        # Warmup.
        time_url("http://127.0.0.1:18096/v1/chat/completions", 20)
        direct = time_url("http://127.0.0.1:18095/v1/chat/completions", N)
        via_proxy = time_url("http://127.0.0.1:18096/v1/chat/completions", N)
        overhead = via_proxy - direct
        print(f"direct:   {direct:.3f} ms mean")
        print(f"proxy:    {via_proxy:.3f} ms mean")
        print(f"overhead: {overhead:.3f} ms mean ({100 * overhead / direct:.1f}%)", flush=True)
    finally:
        proxy.terminate()
        mock.terminate()
        proxy.wait(timeout=5)
        mock.wait(timeout=5)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
