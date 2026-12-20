#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors
"""GPU-free, network-free tests for tools/extract_glm5_mtp_sidecar.py.

Synthetic safetensors shards are served by a local Range-capable http.server on 127.0.0.1 (the
tool is pointed at it through HF_ENDPOINT); every request is recorded so the tests can prove only
the header ranges and the selected tensors' bytes are ever transferred.
"""

from __future__ import annotations

import contextlib
import hashlib
import http.server
import io
import json
import os
import re
import struct
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

import extract_glm5_mtp_sidecar as tool  # noqa: E402

REPO = "zai-org/GLM-5.3-Flash"
L = 45
P = f"model.language_model.layers.{L}."
ALT = f"model.layers.{L}."
DTYPE_SIZE = {"F8_E4M3": 1, "BF16": 2, "F16": 2, "F32": 4, "I32": 4, "I16": 2, "U8": 1, "I8": 1}


# ------------------------------------------------------------------ synthetic checkpoint


def prod(shape):
    n = 1
    for d in shape:
        n *= d
    return n


def tensor_bytes(name, dtype, shape):
    n = prod(shape) * DTYPE_SIZE[dtype]
    out = bytearray()
    ctr = 0
    while len(out) < n:
        out += hashlib.sha256(f"{name}/{ctr}".encode()).digest()
        ctr += 1
    return bytes(out[:n])


def st_write(tensors):
    """tensors: ordered list of (name, dtype, shape[, raw]) -> (shard bytes, header dict)."""
    hdr, blobs, off = {"__metadata__": {"format": "pt"}}, [], 0
    for ent in tensors:
        name, dtype, shape = ent[:3]
        raw = ent[3] if len(ent) > 3 else tensor_bytes(name, dtype, shape)
        hdr[name] = {"dtype": dtype, "shape": shape, "data_offsets": [off, off + len(raw)]}
        blobs.append(raw)
        off += len(raw)
    js = json.dumps(hdr, separators=(",", ":")).encode()
    js += b" " * ((-len(js)) % 8)
    return struct.pack("<Q", len(js)) + js + b"".join(blobs), hdr


def st_read(blob):
    """Tiny pure-Python safetensors reader: returns {name: (dtype, shape, bytes)}, header_len."""
    n = struct.unpack("<Q", blob[:8])[0]
    hdr = json.loads(blob[8:8 + n].decode())
    out = {}
    for name, ent in hdr.items():
        if name == "__metadata__":
            continue
        a, b = ent["data_offsets"]
        out[name] = (ent["dtype"], ent["shape"], blob[8 + n + a:8 + n + b])
    return out, n, hdr


BIG = 100000  # unrelated tensors are large so any leak into the transfer is obvious

SHARD1 = [
    (f"model.language_model.layers.3.self_attn.q_proj.weight", "BF16", [BIG // 4, 2]),
    (P + "eh_proj.weight", "BF16", [4, 8]),
    (P + "enorm.weight", "BF16", [8]),
    (f"model.language_model.layers.3.mlp.gate.weight", "F32", [BIG // 8]),
    (ALT + "hnorm.weight", "BF16", [8]),
    (P + "mlp.experts.0.gate_proj.weight", "F8_E4M3", [64, 64]),
    (f"model.language_model.layers.4.input_layernorm.weight", "BF16", [BIG // 4]),
]
SHARD2 = [
    (f"model.language_model.layers.3.mlp.experts.0.up_proj.weight", "F8_E4M3", [BIG, 1]),
    (P + "mlp.experts.0.gate_proj.weight_scale_inv", "F32", [2, 2]),
    (P + "mlp.experts.0.down_proj.weight", "F8_E4M3", [32, 32]),
    (f"model.language_model.layers.5.mlp.gate.weight", "F32", [BIG // 8]),
    (ALT + "shared_head.norm.weight", "BF16", [8]),
    (P + "mlp.shared_experts.up_proj.weight", "I32", [3, 3]),
    ("model.embed_tokens.weight", "BF16", [BIG // 4]),
]
S1, S2 = "model-00001-of-00062.safetensors", "model-00002-of-00062.safetensors"


def selected(name):
    return name.startswith(P) or name.startswith(ALT)


def norm(name):
    return P + name[len(ALT):] if name.startswith(ALT) else name


def build_repo(shard1=SHARD1, shard2=SHARD2, config=None, weight_map_extra=None):
    files, wm = {}, {}
    for fname, ts in ((S1, shard1), (S2, shard2)):
        blob, _ = st_write(ts)
        files[fname] = blob
        for ent in ts:
            wm[ent[0]] = fname
    wm.update(weight_map_extra or {})
    files["model.safetensors.index.json"] = json.dumps(
        {"metadata": {"total_size": 1}, "weight_map": wm}).encode()
    files["config.json"] = json.dumps(
        config if config is not None else {"model_type": "glm5", "num_hidden_layers": L}
    ).encode()
    return files


def expected_outputs(shard1=SHARD1, shard2=SHARD2):
    exp = {}
    for ts in (shard1, shard2):
        for ent in ts:
            if selected(ent[0]):
                exp[norm(ent[0])] = (ent[1], ent[2],
                                     ent[3] if len(ent) > 3 else tensor_bytes(*ent[:3]))
    return exp


def abs_ranges(blob, keep):
    n = struct.unpack("<Q", blob[:8])[0]
    hdr = json.loads(blob[8:8 + n].decode())
    return [(8 + n + e["data_offsets"][0], 8 + n + e["data_offsets"][1])
            for k, e in hdr.items() if k != "__metadata__" and keep(k)]


# ------------------------------------------------------------------ local HTTP server


class Repo:
    def __init__(self, files):
        self.files = files
        self.log = []  # dicts: file, range, status, auth
        self.fail_after = None  # requests beyond this count answer 500
        self.mode = None  # None | "ignore_range" | "short" | "bad_cr"
        self.lock = threading.Lock()

    def is_data(self, fname, a):
        blob = self.files.get(fname, b"")
        if not fname.endswith(".safetensors"):
            return False
        return a >= 8 + struct.unpack("<Q", blob[:8])[0]


def make_handler(repo):
    class H(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            m = re.fullmatch(r"/(.+?)/resolve/([^/]+)/(.+)", self.path)
            if not m or m.group(1) != REPO:
                self.send_error(404)
                return
            fname = m.group(3)
            rng = self.headers.get("Range")
            with repo.lock:
                count = len(repo.log) + 1
                ent = {"file": fname, "range": None, "status": None,
                       "auth": self.headers.get("Authorization")}
                repo.log.append(ent)
            if fname not in repo.files:
                ent["status"] = 404
                self.send_error(404)
                return
            if repo.fail_after is not None and count > repo.fail_after:
                ent["status"] = 500
                self.send_error(500)
                return
            blob = repo.files[fname]
            if rng is None:
                ent["status"] = 200
                self.send_response(200)
                self.send_header("Content-Length", str(len(blob)))
                self.end_headers()
                self.wfile.write(blob)
                return
            a, b = (int(x) for x in re.fullmatch(r"bytes=(\d+)-(\d+)", rng).groups())
            ent["range"] = (a, b + 1)
            data = repo.is_data(fname, a)
            if repo.mode == "ignore_range":
                ent["status"] = 200
                self.send_response(200)
                self.send_header("Content-Length", str(len(blob)))
                self.end_headers()
                self.wfile.write(blob)
                return
            body = blob[a:b + 1]
            ent["status"] = 206
            if repo.mode == "bad_cr" and data:
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {a + 1}-{b + 1}/{len(blob)}")
            else:
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {a}-{b}/{len(blob)}")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            if repo.mode == "short" and data:
                self.wfile.write(body[:len(body) // 2])
                self.wfile.flush()
                self.close_connection = True
                return
            self.wfile.write(body)

    return H


@contextlib.contextmanager
def serve(files):
    repo = Repo(files)
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), make_handler(repo))
    th = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
    th.start()
    repo.url = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        yield repo
    finally:
        srv.shutdown()
        srv.server_close()
        th.join(5)


def run_tool(argv, endpoint=None, token=""):
    out, err = io.StringIO(), io.StringIO()
    env = {"HF_ENDPOINT": endpoint or "http://127.0.0.1:1", "HF_TOKEN": token}
    with mock.patch.dict(os.environ, env), contextlib.redirect_stdout(out), \
            contextlib.redirect_stderr(err):
        try:
            rc = tool.main(argv)
        except SystemExit as e:
            rc = e.code
    return rc, out.getvalue(), err.getvalue()


FAST = ["--retries", "1", "--backoff", "0"]


def data_reqs(repo, start=0):
    return [e for e in repo.log[start:] if e["range"] and repo.is_data(e["file"], e["range"][0])]


def check_output(out_dir, files):
    blob = Path(out_dir, "model.safetensors").read_bytes()
    got, n, hdr = st_read(blob)
    exp = expected_outputs()
    assert set(got) == set(exp), (sorted(got), sorted(exp))
    for name, (dtype, shape, raw) in exp.items():
        assert got[name] == (dtype, shape, raw), name
    assert all(k == "__metadata__" or k.startswith(P) for k in hdr)
    assert hdr["__metadata__"] == {"format": "pt"}
    # alignment / padding / layout
    assert n % 8 == 0 and (8 + n) % 8 == 0
    raw_hdr = blob[8:8 + n]
    assert raw_hdr.endswith(b"}") or raw_hdr.rstrip(b" ").endswith(b"}")
    assert raw_hdr[len(raw_hdr.rstrip(b" ")):] == b" " * (n - len(raw_hdr.rstrip(b" ")))
    off = 0
    names = [k for k in hdr if k != "__metadata__"]
    assert names == sorted(names), "tensors must be laid out in sorted-name order"
    for k in names:
        a, b = hdr[k]["data_offsets"]
        assert a == off, k
        off = b
    assert 8 + n + off == len(blob)
    assert Path(out_dir, "config.json").read_bytes() == files["config.json"]
    return blob


# ------------------------------------------------------------------ tests


def test_remote_round_trip_and_minimal_transfer() -> None:
    files = build_repo()
    shard_total = len(files[S1]) + len(files[S2])
    with serve(files) as repo, tempfile.TemporaryDirectory() as td:
        out = os.path.join(td, "sidecar")
        rc, so, se = run_tool(["--repo", REPO, "--out", out, "--gap-kb", "0"] + FAST,
                              repo.url, token="s3cret-token")
        assert rc == 0, (rc, so, se)
        check_output(out, files)
        assert "xe-serve --model <main_model_dir> --mtp-weights" in so and "--mtp-k 3" in so
        assert "s3cret-token" not in so + se
        assert all(e["auth"] == "Bearer s3cret-token" for e in repo.log)
        assert not Path(out, "model.safetensors.part").exists()
        assert not Path(out, "model.safetensors.part.state").exists()
        # request audit: whole-file GETs only for index/config, everything else is a 206 range
        for e in repo.log:
            if e["range"] is None:
                assert e["file"] in ("model.safetensors.index.json", "config.json"), e
            else:
                assert e["status"] == 206, e
        sel = {S1: abs_ranges(files[S1], selected), S2: abs_ranges(files[S2], selected)}
        unrel = {S1: abs_ranges(files[S1], lambda k: not selected(k)),
                 S2: abs_ranges(files[S2], lambda k: not selected(k))}
        transferred = 0
        for e in repo.log:
            if e["range"] is None:
                continue
            a, b = e["range"]
            transferred += b - a
            n = struct.unpack("<Q", files[e["file"]][:8])[0]
            if (a, b) in ((0, 8), (8, 8 + n)):
                continue  # header reads
            assert any(sa <= a and b <= sb for sa, sb in sel[e["file"]]) or any(
                # merged run of adjacent selected tensors
                a == sel_a and b <= sel_b for sel_a, sel_b in _merged(sel[e["file"]])), e
            assert not any(a < ub and ua < b for ua, ub in unrel[e["file"]]), e
        assert transferred < shard_total // 10, (transferred, shard_total)
        # adjacent selected tensors were coalesced into fewer requests than tensors
        assert len(data_reqs(repo)) < len(expected_outputs())


def _merged(rs):
    out = []
    for a, b in sorted(rs):
        if out and a == out[-1][1]:
            out[-1] = (out[-1][0], b)
        else:
            out.append((a, b))
    return out


def test_dry_run_writes_nothing() -> None:
    files = build_repo()
    with serve(files) as repo, tempfile.TemporaryDirectory() as td:
        out = os.path.join(td, "never")
        rc, so, se = run_tool(["--out", out, "--dry-run"], repo.url)
        assert rc == 0 and not os.path.exists(out), (rc, se)
        assert "plan:" in so and "8 tensors" in so and "range request" in so and S1 in so
        rc, so, se = run_tool(["--dry-run"], repo.url)  # --out not needed
        assert rc == 0
        assert not data_reqs(repo), "dry run must not download tensor bytes"


def test_usage_errors() -> None:
    rc, _, _ = run_tool([])
    assert rc == 2  # --out required
    rc, _, _ = run_tool(["--out", "x", "--chunk-mb", "0"])
    assert rc == 2


def test_local_dir_with_and_without_index() -> None:
    files = build_repo()
    with tempfile.TemporaryDirectory() as td:
        src = os.path.join(td, "src")
        os.makedirs(src)
        for k, v in files.items():
            Path(src, k).write_bytes(v)
        out = os.path.join(td, "o1")
        rc, so, se = run_tool(["--local-dir", src, "--out", out])  # endpoint unroutable
        assert rc == 0, (so, se)
        check_output(out, files)
        os.remove(os.path.join(src, "model.safetensors.index.json"))
        out2 = os.path.join(td, "o2")
        rc, so, se = run_tool(["--local-dir", src, "--out", out2])
        assert rc == 0, (so, se)
        assert check_output(out2, files) == Path(out, "model.safetensors").read_bytes()
        # truncated local shard fails closed
        hl = struct.unpack("<Q", files[S2][:8])[0]
        Path(src, S2).write_bytes(files[S2][:8 + hl + 40])
        rc, so, se = run_tool(["--local-dir", src, "--out", os.path.join(td, "o3")])
        assert rc == 1 and "truncated" in se, (rc, se)
        assert not os.path.exists(os.path.join(td, "o3", "model.safetensors"))


def test_nested_text_config_and_layer_override() -> None:
    cfg = {"model_type": "glm5", "text_config": {"num_hidden_layers": L}}
    files = build_repo(config=cfg)
    with serve(files) as repo, tempfile.TemporaryDirectory() as td:
        rc, so, se = run_tool(["--out", os.path.join(td, "a")] + FAST, repo.url)
        assert rc == 0, (so, se)
        check_output(os.path.join(td, "a"), files)
        # config without a layer count needs --layer
        files2 = build_repo(config={"model_type": "glm5"})
    with serve(files2) as repo, tempfile.TemporaryDirectory() as td:
        rc, _, se = run_tool(["--out", os.path.join(td, "b")] + FAST, repo.url)
        assert rc == 2 and "--layer" in se
        rc, so, se = run_tool(["--out", os.path.join(td, "b"), "--layer", str(L)] + FAST, repo.url)
        assert rc == 0, (so, se)
        # a layer without the NextN marker is rejected
        rc, _, se = run_tool(["--out", os.path.join(td, "c"), "--layer", "3"] + FAST, repo.url)
        assert rc == 2 and "eh_proj.weight" in se
        rc, _, se = run_tool(["--out", os.path.join(td, "d"), "--layer", "99"] + FAST, repo.url)
        assert rc == 2 and "no tensors" in se


def test_resume_after_interruption() -> None:
    files = build_repo()
    with serve(files) as repo, tempfile.TemporaryDirectory() as td:
        out = os.path.join(td, "sidecar")
        argv = ["--out", out, "--gap-kb", "0", "--chunk-mb", "0.001", "--retries", "0",
                "--backoff", "0"]
        repo.fail_after = 2 + 2 * 2 + 4  # index, config, 2 header reads x 2 shards, 4 data reads
        rc, so, se = run_tool(argv, repo.url)
        assert rc == 1, (rc, so, se)
        part = Path(out, "model.safetensors.part")
        state = Path(out, "model.safetensors.part.state")
        assert part.exists() and state.exists() and not Path(out, "model.safetensors").exists()
        done = json.loads(state.read_text())["done"]
        assert 0 < len(done) <= 4
        first_ok = {(e["file"], e["range"]) for e in data_reqs(repo) if e["status"] == 206}
        assert len(first_ok) == len(done)
        mark = len(repo.log)
        repo.fail_after = None
        rc, so, se = run_tool(argv, repo.url)
        assert rc == 0, (rc, so, se)
        check_output(out, files)
        second = {(e["file"], e["range"]) for e in data_reqs(repo, mark)}
        assert second and not (second & first_ok), "completed ranges were requested again"
        assert not part.exists() and not state.exists()


def test_resume_with_changed_plan_restarts_cleanly() -> None:
    files = build_repo()
    with serve(files) as repo, tempfile.TemporaryDirectory() as td:
        out = os.path.join(td, "sidecar")
        repo.fail_after = 2 + 4 + 3
        rc, _, _ = run_tool(["--out", out, "--gap-kb", "0", "--chunk-mb", "0.001",
                             "--retries", "0", "--backoff", "0"], repo.url)
        assert rc == 1
        repo.fail_after = None
        rc, so, se = run_tool(["--out", out, "--gap-kb", "0"] + FAST, repo.url)  # other chunking
        assert rc == 0, (so, se)
        check_output(out, files)


def test_idempotent_rerun() -> None:
    files = build_repo()
    with serve(files) as repo, tempfile.TemporaryDirectory() as td:
        out = os.path.join(td, "sidecar")
        assert run_tool(["--out", out] + FAST, repo.url)[0] == 0
        before = Path(out, "model.safetensors").read_bytes()
        mark = len(repo.log)
        rc, so, se = run_tool(["--out", out] + FAST, repo.url)
        assert rc == 0 and "already complete" in so, (so, se)
        assert not data_reqs(repo, mark)
        assert Path(out, "model.safetensors").read_bytes() == before
        # a corrupted-size output is detected and rebuilt
        Path(out, "model.safetensors").write_bytes(before[:-1])
        rc, so, se = run_tool(["--out", out] + FAST, repo.url)
        assert rc == 0
        assert Path(out, "model.safetensors").read_bytes() == before


def test_short_read_fails_closed() -> None:
    files = build_repo()
    with serve(files) as repo, tempfile.TemporaryDirectory() as td:
        repo.mode = "short"
        out = os.path.join(td, "sidecar")
        rc, so, se = run_tool(["--out", out] + FAST, repo.url)
        assert rc == 1, (so, se)
        assert not os.path.exists(os.path.join(out, "model.safetensors"))
        assert not data_reqs(repo) == [], "the data read must have been attempted"


def test_bad_content_range_fails_closed() -> None:
    files = build_repo()
    with serve(files) as repo, tempfile.TemporaryDirectory() as td:
        repo.mode = "bad_cr"
        out = os.path.join(td, "sidecar")
        rc, so, se = run_tool(["--out", out] + FAST, repo.url)
        assert rc == 1 and "Content-Range" in se, (rc, se)
        assert not os.path.exists(os.path.join(out, "model.safetensors"))


def test_server_ignoring_range_fails_closed() -> None:
    files = build_repo()
    with serve(files) as repo, tempfile.TemporaryDirectory() as td:
        repo.mode = "ignore_range"
        out = os.path.join(td, "sidecar")
        rc, so, se = run_tool(["--out", out] + FAST, repo.url)
        assert rc == 1 and "Range ignored" in se, (rc, se)
        assert not os.path.exists(os.path.join(out, "model.safetensors"))
        ranged = [e for e in repo.log if e["range"]]
        assert len(ranged) == 1, "a Range-ignoring server must not be retried"


def test_missing_marker_tensor_fails_closed() -> None:
    s1 = [t for t in SHARD1 if t[0] != P + "eh_proj.weight"]
    files = build_repo(shard1=s1)
    with serve(files) as repo, tempfile.TemporaryDirectory() as td:
        rc, _, se = run_tool(["--out", os.path.join(td, "o")] + FAST, repo.url)
        assert rc == 2 and "eh_proj.weight" in se
        assert not data_reqs(repo)


def test_duplicate_after_normalization_fails_closed() -> None:
    dup = (ALT + "enorm.weight", "BF16", [8])  # same tensor as P + "enorm.weight"
    files = build_repo(shard2=SHARD2 + [dup])
    with serve(files) as repo, tempfile.TemporaryDirectory() as td:
        rc, _, se = run_tool(["--out", os.path.join(td, "o")] + FAST, repo.url)
        assert rc == 2 and "duplicate" in se, (rc, se)
        assert not os.path.exists(os.path.join(td, "o"))


def test_size_and_dtype_mismatch_fail_closed() -> None:
    bad_size = [(P + "eh_proj.weight", "BF16", [4, 8], b"\0" * 10)] + SHARD1[2:]
    files = build_repo(shard1=bad_size)
    with serve(files) as repo, tempfile.TemporaryDirectory() as td:
        rc, _, se = run_tool(["--out", os.path.join(td, "o")] + FAST, repo.url)
        assert rc == 1 and "needs 64" in se, (rc, se)
    bad_dtype = [SHARD1[1], (P + "weird.weight", "F64", [2], b"\0" * 16)]
    files = build_repo(shard1=bad_dtype, shard2=[SHARD2[1]])
    with serve(files) as repo, tempfile.TemporaryDirectory() as td:
        rc, _, se = run_tool(["--out", os.path.join(td, "o")] + FAST, repo.url)
        assert rc == 1 and "unsupported dtype" in se, (rc, se)


def test_make_requests_coalescing_and_chunking() -> None:
    def t(a, b):
        return {"abs_start": a, "abs_end": b}

    st = {"s": [t(0, 10), t(10, 20), t(25, 30), t(1000, 1010), t(2000, 2500)]}
    r = tool.make_requests(st, gap=0, chunk=10**6)
    assert [(x["a"], x["b"]) for x in r] == [(0, 20), (25, 30), (1000, 1010), (2000, 2500)]
    r = tool.make_requests(st, gap=5, chunk=10**6)
    assert [(x["a"], x["b"]) for x in r] == [(0, 30), (1000, 1010), (2000, 2500)]
    r = tool.make_requests(st, gap=100000, chunk=1100)
    assert [(x["a"], x["b"]) for x in r] == [(0, 1010), (2000, 2500)]
    r = tool.make_requests(st, gap=0, chunk=200)  # oversize tensor split, never merged
    assert [(x["a"], x["b"]) for x in r][-3:] == [(2000, 2200), (2200, 2400), (2400, 2500)]
    assert all(x["b"] - x["a"] <= 200 for x in r)


def test_header_layout_helper() -> None:
    ts = [{"name": "b", "dtype": "F32", "shape": [3], "nbytes": 12},
          {"name": "a", "dtype": "BF16", "shape": [2, 2], "nbytes": 8}]
    prefix, size = tool.build_out_header(ts)
    n = struct.unpack("<Q", prefix[:8])[0]
    assert size == 20 and len(prefix) == 8 + n and n % 8 == 0
    hdr = json.loads(prefix[8:])
    assert hdr["a"]["data_offsets"] == [0, 8] and hdr["b"]["data_offsets"] == [8, 20]


def main() -> int:
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"  ok {name}")
    print("test_extract_glm5_mtp_sidecar: ALL PASSED")
    return 0


# ==================================================================== EXL3 MTP quantizer
#
# tools/quantize_glm5_mtp_exl3.py turns the extracted FP8 sidecar into a native EXL3 (mul1)
# sidecar.  These tests build a tiny synthetic FP8 layer-45 sidecar (H=128, I=128, E=4),
# quantize it in-process, and check the engine contract: tensor inventory/dtypes/shapes
# (a faithful mirror of glm5_validate_mtp_sidecar -> validate_mtp_layer_tensors ->
# validate_mlp_tensors), byte-identical passthrough of the non-expert tensors, the F16
# router weight, EXL3 geometry, decode SNR through the engine-exact reader, determinism
# and fail-closed behavior.

import numpy as np  # noqa: E402

import quantize_glm5_mtp_exl3 as qtool  # noqa: E402

QH, QMI, QE = 128, 128, 4
QLAYERS = 4
QL, QKL, QAH, QQK, QVV = 64, 64, 2, 64, 32
QIH, QID = 32, 128
QP = f"model.language_model.layers.{QLAYERS}."


def _q_bf16(vals):
    u32 = np.asarray(vals, dtype=np.float32).view(np.uint32) >> np.uint32(16)
    return u16_bytes(u32)


def _q_f16(vals):
    return u16_bytes(np.asarray(vals, dtype=np.float16).view(np.uint16))


def _q_f32(vals):
    return np.ascontiguousarray(np.asarray(vals, dtype="<f4")).tobytes()


def _q_e4m3_codes(x):
    """Round float32 to the e4m3fn grid; returns uint8 codes (S.1111.111 reserved)."""
    codes, grid = [], []
    for b in range(256):
        v = _q_e4m3_value(b)
        if not np.isnan(v):
            codes.append(b)
            grid.append(float(v))
    order = np.argsort(np.array(grid))
    codes = np.array(codes, dtype=np.uint8)[order]
    grid = np.array(grid)[order]
    mag = np.abs(x).reshape(-1)
    idx = np.abs(grid[None, :] - mag[:, None]).argmin(axis=1)
    out = codes[idx].reshape(x.shape)
    return np.where(np.signbit(x), out | 0x80, out).astype(np.uint8)


def _q_e4m3_value(b):
    s = (b >> 7) & 1
    e = (b >> 3) & 0xF
    m = b & 0x7
    if e == 15 and m == 7:
        return np.nan
    if e == 0:
        v = m * 2.0 ** -9
    else:
        v = (1.0 + m / 8.0) * 2.0 ** (e - 7)
    return -v if s else v


def _q_fp8_linear(t, rng, name, n, k):
    vals = rng.standard_normal((n, k)) * 0.03
    t[name + ".weight"] = ("F8_E4M3", [n, k], _q_e4m3_codes(vals).tobytes())
    t[name + ".weight_scale_inv"] = ("F32", [(n + 127) // 128, (k + 127) // 128],
                                     _q_f32(np.ones(((n + 127) // 128, (k + 127) // 128))))


_QFIX_TENSORS = None


def _q_fixture_tensors():
    global _QFIX_TENSORS
    if _QFIX_TENSORS is not None:
        return _QFIX_TENSORS
    rng = np.random.default_rng(4242)
    t = {}

    def add(name, dtype, shape, raw):
        t[name] = (dtype, shape, raw)

    add(QP + "eh_proj.weight", "BF16", [QH, 2 * QH], _q_bf16(rng.standard_normal((QH, 2 * QH)) * 0.02))
    for nm in ("enorm.weight", "hnorm.weight", "shared_head.norm.weight",
               "input_layernorm.weight", "post_attention_layernorm.weight"):
        add(QP + nm, "BF16", [QH], _q_bf16(np.ones(QH)))
    for nm, n, k in (("q_a_proj", QL, QH), ("q_b_proj", QAH * QQK, QL),
                     ("kv_a_proj_with_mqa", QKL, QH), ("o_proj", QH, QAH * QVV)):
        _q_fp8_linear(t, rng, QP + f"self_attn.{nm}", n, k)
    add(QP + "self_attn.q_a_layernorm.weight", "BF16", [QL], _q_bf16(np.ones(QL)))
    add(QP + "self_attn.kv_a_layernorm.weight", "BF16", [QKL], _q_bf16(np.ones(QKL)))
    add(QP + "self_attn.kv_b_proj.weight", "BF16", [QAH * (QQK + QVV), QKL],
        _q_bf16(rng.standard_normal((QAH * (QQK + QVV), QKL)) * 0.02))
    ip = QP + "self_attn.indexer."
    add(ip + "wq_b.weight", "BF16", [QIH * QID, QL], _q_bf16(rng.standard_normal((QIH * QID, QL)) * 0.02))
    add(ip + "wk.weight", "BF16", [QID, QH], _q_bf16(rng.standard_normal((QID, QH)) * 0.02))
    add(ip + "k_norm.weight", "BF16", [QID], _q_bf16(np.ones(QID)))
    add(ip + "k_norm.bias", "BF16", [QID], _q_bf16(np.zeros(QID)))
    add(ip + "weights_proj.weight", "BF16", [QIH, QH], _q_bf16(rng.standard_normal((QIH, QH)) * 0.02))
    add(ip + "index_kpool_compress_ape", "BF16", [4, QID], _q_bf16(rng.standard_normal((4, QID)) * 0.01))
    add(ip + "index_kpool_compress_gate", "BF16", [QID, QH],
        _q_bf16(rng.standard_normal((QID, QH)) * 0.015))
    add(QP + "mlp.gate.weight", "BF16", [QE, QH], _q_bf16(rng.standard_normal((QE, QH)) * 0.02))
    add(QP + "mlp.gate.e_score_correction_bias", "F32", [QE], _q_f32(np.zeros(QE)))
    for nm, n, k in (("gate_proj", QMI, QH), ("up_proj", QMI, QH), ("down_proj", QH, QMI)):
        _q_fp8_linear(t, rng, QP + f"mlp.shared_experts.{nm}", n, k)
    for eid in range(QE):
        for nm, n, k in (("gate_proj", QMI, QH), ("up_proj", QMI, QH), ("down_proj", QH, QMI)):
            _q_fp8_linear(t, rng, QP + f"mlp.experts.{eid}.{nm}", n, k)
    _QFIX_TENSORS = t
    return t


def _q_config():
    return {
        "model_type": "glm5_next",
        "quantization_config": {"fmt": "e4m3", "weight_block_size": [128, 128]},
        "text_config": {
            "model_type": "glm5_next_text", "vocab_size": 512, "hidden_size": QH,
            "intermediate_size": 256, "moe_intermediate_size": QMI,
            "num_hidden_layers": QLAYERS, "num_attention_heads": QAH, "num_key_value_heads": QAH,
            "q_lora_rank": QL, "kv_lora_rank": QKL, "qk_head_dim": QQK, "qk_nope_head_dim": QQK,
            "qk_rope_head_dim": 0, "v_head_dim": QVV, "mla_use_nope": True,
            "max_position_embeddings": 4096, "rms_norm_eps": 1e-5, "num_nextn_predict_layers": 0,
            "layer_types": ["linear_attention"] * 3 + ["deepseek_sparse_attention"],
            "mlp_layer_types": ["dense"] * 3 + ["sparse"], "indexer_types": ["full"] * 4,
            "linear_attn_config": {"num_heads": 2, "head_dim": 64, "short_conv_kernel_size": 4,
                                   "gate_lower_bound": -5.0, "kda_layers": [0, 1, 2],
                                   "full_attn_layers": [3]},
            "index_n_heads": QIH, "index_head_dim": QID, "index_topk": 2048, "index_kpool": 4,
            "index_kpool_compress": True, "index_kpool_always_select_tail": True,
            "index_share_for_mtp_iteration": True, "indexer_rope_interleave": True,
            "first_k_dense_replace": 3, "n_shared_experts": 1, "n_routed_experts": QE,
            "num_experts_per_tok": 2, "n_group": 1, "topk_group": 1, "norm_topk_prob": True,
            "routed_scaling_factor": 2.5, "swiglu_limit": 10.0, "scoring_func": "sigmoid",
            "topk_method": "noaux_tc", "hidden_act": "silu", "mhc": True, "hc_mult": 4,
            "hc_sinkhorn_iters": 20, "hc_eps": 1e-6,
        },
    }


def _q_dims():
    return {"num_hidden_layers": QLAYERS, "hidden_size": QH, "moe_intermediate_size": QMI,
            "n_routed_experts": QE, "n_shared_experts": 1, "q_lora_rank": QL, "kv_lora_rank": QKL,
            "num_attention_heads": QAH, "qk_nope_head_dim": QQK, "qk_rope_head_dim": 0,
            "v_head_dim": QVV, "qk_head_dim": QQK}


def _q_write_sidecar(root, tensors=None, config=None):
    os.makedirs(root, exist_ok=True)
    src = tensors if tensors is not None else _q_fixture_tensors()
    entries = [(name, dtype, shape, raw) for name, (dtype, shape, raw) in src.items()]
    blob, _ = st_write(entries)
    Path(root, "model.safetensors").write_bytes(blob)
    Path(root, "config.json").write_text(json.dumps(config if config is not None else _q_config(),
                                                    indent=1))
    return root


def run_quantizer(argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            rc = qtool.main(argv)
        except SystemExit as e:
            rc = e.code
    return rc, out.getvalue(), err.getvalue()


def _q_exl3_bases():
    shapes = (("gate_proj", QMI, QH), ("up_proj", QMI, QH), ("down_proj", QH, QMI))
    bases = [(QP + f"mlp.shared_experts.{nm}", n, k) for nm, n, k in shapes]
    for eid in range(QE):
        bases += [(QP + f"mlp.experts.{eid}.{nm}", n, k) for nm, n, k in shapes]
    return bases


def u16_bytes(u16):  # used by the fixture writers above
    return np.ascontiguousarray(np.asarray(u16, dtype="<u2")).tobytes()


def test_quantize_glm5_mtp_exl3_roundtrip_and_contract() -> None:
    dims = _q_dims()
    with tempfile.TemporaryDirectory() as td:
        _q_write_sidecar(os.path.join(td, "in"))
        rc, so, se = run_quantizer([os.path.join(td, "in"), "--out", os.path.join(td, "out"),
                                    "--bpw", "3.0", "--beam", "64", "--rounds", "2",
                                    "--workers", "4", "--verify", "--min-snr", "15.0",
                                    "--verify-experts", "4"])
        assert rc == 0, (rc, so, se)
        # config.json is carried through byte-identical; quantization_config.json is exl3/mul1
        assert Path(os.path.join(td, "out", "config.json")).read_bytes() == \
            Path(os.path.join(td, "in", "config.json")).read_bytes()
        qcfg = json.loads(Path(os.path.join(td, "out", "quantization_config.json")).read_text())
        assert qcfg["quant_method"] == "exl3" and qcfg["codebook"] == "mul1" and qcfg["bits"] == 3.0
        bases = {b for b, _, _ in _q_exl3_bases()}
        assert set(qcfg["tensor_storage"]) == bases
        for base, meta in qcfg["tensor_storage"].items():
            assert meta["quant_format"] == "exl3" and meta["bits_per_weight"] == 3.0
            assert set(meta["stored_tensors"]) == {f"{base}.trellis", f"{base}.suh",
                                                   f"{base}.svh", f"{base}.mul1"}
        # per-projection report: every quantized matrix with its honest engine-decode SNR
        report = json.loads(Path(os.path.join(td, "out", "quantization_report.json")).read_text())
        assert {m["base"] for m in report["matrices"]} == bases
        assert all(isinstance(m["snr_db"], float) and m["snr_db"] >= 15.0
                   for m in report["matrices"])
        assert report["layer"] == QLAYERS and report["seed"] == 0
        # full engine contract on the output: the pure-Python mirror of glm5_validate_mtp_sidecar
        out_reader = qtool.StReader(os.path.join(td, "out", "model.safetensors"))
        qtool.expect_schema(out_reader, QP, dims, "exl3")
        in_reader = qtool.StReader(os.path.join(td, "in", "model.safetensors"))
        # every non-expert tensor is a byte-identical copy; the router weight is BF16 -> F16
        gate = QP + "mlp.gate.weight"
        for name, dtype, shape in in_reader.infos():
            if name.startswith(QP + "mlp.experts.") or name.startswith(QP + "mlp.shared_experts."):
                assert not out_reader.has(name), name  # replaced by EXL3 tensors
                continue
            assert out_reader.has(name), name
            if name != gate:
                assert in_reader.raw(name) == out_reader.raw(name), name
        gate_vals = out_reader.data(gate).view(np.float16).astype(np.float32)
        gate_ref = (np.asarray(in_reader.data(gate), dtype=np.uint16).astype(np.uint32)
                    << np.uint32(16)).view(np.float32)
        np.testing.assert_allclose(gate_vals, gate_ref.astype(np.float16).astype(np.float32),
                                   rtol=0, atol=0)
        # EXL3 payload checks + independent decode SNR at the 15 dB floor
        for base, n, k in _q_exl3_bases():
            assert out_reader.get(base + ".mul1")["shape"] == []
            assert struct.unpack("<i", out_reader.raw(base + ".mul1"))[0] == 1
            suh = out_reader.data(base + ".suh").view(np.float16).astype(np.float32)
            svh = out_reader.data(base + ".svh").view(np.float16).astype(np.float32)
            assert set(np.unique(suh)).issubset({-1.0, 1.0})
            assert np.isfinite(svh).all() and (svh != 0).all()
            trellis = np.asarray(out_reader.data(base + ".trellis"), dtype=np.uint16)
            assert trellis.shape == (k // 16, n // 16, 8 * 6) and trellis.dtype == np.uint16
            what = qtool.decode_matrix(trellis, suh, svh, 6)  # [K, N]
            ref = qtool.dequant_fp8(np.asarray(in_reader.data(base + ".weight")),
                                    np.asarray(in_reader.data(base + ".weight_scale_inv"),
                                               dtype=np.float32))
            err = np.ascontiguousarray(what.T) - ref
            snr = 10.0 * np.log10(float((ref.astype(np.float64) ** 2).sum()) /
                                  max(float((err.astype(np.float64) ** 2).sum()), 1e-30))
            assert snr >= 15.0, (base, snr)
            assert np.isfinite(what).all()
        assert "xe-serve --model <main_model_dir> --mtp-weights" in so


def test_quantize_glm5_mtp_exl3_deterministic() -> None:
    with tempfile.TemporaryDirectory() as td:
        _q_write_sidecar(os.path.join(td, "in"))
        argv = [os.path.join(td, "in"), "--bpw", "3.0", "--beam", "32", "--rounds", "1",
                "--workers", "4"]
        rc1, _, _ = run_quantizer(argv + ["--out", os.path.join(td, "a")])
        rc2, _, _ = run_quantizer(argv + ["--out", os.path.join(td, "b")])
        assert rc1 == 0 and rc2 == 0
        assert Path(os.path.join(td, "a", "model.safetensors")).read_bytes() == \
            Path(os.path.join(td, "b", "model.safetensors")).read_bytes()


def test_quantize_glm5_mtp_exl3_bpw25_shapes_and_snr() -> None:
    with tempfile.TemporaryDirectory() as td:
        _q_write_sidecar(os.path.join(td, "in"))
        rc, so, se = run_quantizer([os.path.join(td, "in"), "--out", os.path.join(td, "out"),
                                    "--bpw", "2.5", "--beam", "32", "--rounds", "1",
                                    "--workers", "4", "--verify", "--min-snr", "11.5"])
        assert rc == 0, (rc, so, se)
        reader = qtool.StReader(os.path.join(td, "out", "model.safetensors"))
        for base, n, k in _q_exl3_bases():
            trellis = np.asarray(reader.data(base + ".trellis"), dtype=np.uint16)
            assert trellis.shape == (k // 16, n // 16, 8 * 5), (base, trellis.shape)  # bits2=5
        qcfg = json.loads(Path(os.path.join(td, "out", "quantization_config.json")).read_text())
        assert qcfg["bits"] == 2.5
        assert all(m["bits_per_weight"] == 2.5 for m in qcfg["tensor_storage"].values())
        # the reported minimum SNR must clear the 2.5 bpw bar (engine-decoded, honest)
        for line in so.splitlines():
            if "SNR dB: min" in line:
                min_snr = float(line.split("min ")[1].split(" ")[0])
                assert min_snr >= 12.5, (line, min_snr)
                break
        else:
            raise AssertionError("quantizer printed no SNR summary")


def test_quantize_glm5_mtp_exl3_fails_closed() -> None:
    dims = _q_dims()
    with tempfile.TemporaryDirectory() as td:
        root = os.path.join(td, "in")
        _q_write_sidecar(root)
        # unsupported bpw -> usage error
        rc, _, se = run_quantizer([root, "--out", os.path.join(td, "o1"), "--bpw", "3.1"])
        assert rc == 2 and "bpw" in se
        # missing routed expert tensor -> schema error, nothing written
        t = {k: v for k, v in _q_fixture_tensors().items()
             if k != QP + "mlp.experts.2.down_proj.weight"}
        _q_write_sidecar(os.path.join(td, "in_missing"), t)
        rc, _, se = run_quantizer([os.path.join(td, "in_missing"), "--out",
                                   os.path.join(td, "o2"), "--workers", "1"])
        assert rc == 2 and "experts.2.down_proj.weight" in se, se
        assert not os.path.exists(os.path.join(td, "o2"))
        # a sidecar that is already EXL3 is rejected (this tool quantizes FP8 only)
        t2 = dict(_q_fixture_tensors())
        t2[QP + "mlp.experts.0.gate_proj.trellis"] = ("I16", [8, 8, 48], b"\0" * (8 * 8 * 48 * 2))
        _q_write_sidecar(os.path.join(td, "in_exl3"), t2)
        rc, _, se = run_quantizer([os.path.join(td, "in_exl3"), "--out",
                                   os.path.join(td, "o3"), "--workers", "1"])
        assert rc == 2 and "already EXL3" in se, se
        # NaN e4m3 payload (code 0x7F) fails closed during quantization
        t3 = dict(_q_fixture_tensors())
        raw = bytearray(t3[QP + "mlp.experts.1.up_proj.weight"][2])
        raw[0] = 0x7F
        t3[QP + "mlp.experts.1.up_proj.weight"] = ("F8_E4M3", [QMI, QH], bytes(raw))
        _q_write_sidecar(os.path.join(td, "in_nan"), t3)
        rc, _, se = run_quantizer([os.path.join(td, "in_nan"), "--out",
                                   os.path.join(td, "o4"), "--workers", "1"])
        assert rc == 1 and "NaN" in se, se
        assert not os.path.exists(os.path.join(td, "o4", "model.safetensors"))


class TestExtractGlm5MtpSidecar(unittest.TestCase):
    """unittest entry point so `python3 -m unittest tests/test_extract_glm5_mtp_sidecar.py`
    runs the same plain-function tests as the direct `python3 tests/...` invocation."""


def _register_plain_tests():
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            setattr(TestExtractGlm5MtpSidecar, name, lambda self, f=fn: f())


_register_plain_tests()


if __name__ == "__main__":
    sys.exit(main())
