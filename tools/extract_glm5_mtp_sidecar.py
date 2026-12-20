#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors
"""Build a GLM-5.3-Flash layer-45 NextN ("MTP") sidecar without downloading the whole checkpoint.

The official ``zai-org/GLM-5.3-Flash`` checkpoint is several hundred GiB, but the NextN draft
block (layer index == ``num_hidden_layers``, 45 for GLM-5.3-Flash) lives in two shards and is only
about 7 GiB.  This tool reads ``model.safetensors.index.json`` and ``config.json``, reads the
safetensors headers of the needed shards with HTTP Range requests, and downloads only the byte
ranges of the selected layer tensors.  The result is one self-contained ``model.safetensors`` with
the tensor names normalized to ``model.language_model.layers.<L>.`` plus a copy of ``config.json``,
i.e. a directory that is valid for ``xe-serve ... --mtp-weights <out_dir> --mtp-k 3``.

Pure standard library (urllib, struct, json, argparse, hashlib): no torch, numpy, safetensors,
requests or huggingface_hub.

Examples::

    # Remote (default repo/revision); inspect the plan first, nothing is written
    python3 tools/extract_glm5_mtp_sidecar.py --out ./glm5-mtp --dry-run

    # Remote extraction (resumable: re-run the same command after an interruption)
    python3 tools/extract_glm5_mtp_sidecar.py --out ./glm5-mtp

    # Gated/private mirror or custom endpoint
    HF_ENDPOINT=https://hf-mirror.example HF_TOKEN=... \\
        python3 tools/extract_glm5_mtp_sidecar.py --repo zai-org/GLM-5.3-Flash --out ./glm5-mtp

    # You already have the shards locally (no network at all)
    python3 tools/extract_glm5_mtp_sidecar.py --local-dir /path/to/GLM-5.3-Flash --out ./glm5-mtp

    # Launch with the sidecar
    xe-serve --model <main_model_dir> --mtp-weights ./glm5-mtp --mtp-k 3 ...

Environment: ``HF_ENDPOINT`` (default ``https://huggingface.co``), ``HF_TOKEN`` (optional bearer
token; sent only to the endpoint host, never printed).

Exit codes: 0 ok, 2 usage/plan error (no tensors, duplicates, missing ``eh_proj.weight``, ...),
1 download/verify failure (short reads, Range ignored, size mismatch, ...).

Resume model: the output is first written to ``model.safetensors.part`` (pre-sized, header
included) next to ``model.safetensors.part.state`` (JSON, replaced atomically after every completed
range request, after the data was flushed to disk).  A re-run with an identical plan skips the
completed ranges; a different plan restarts cleanly.  Remote bytes cannot be hashed, so integrity
rests on exact Range/Content-Range/length checks and on the per-tensor dtype*shape size check.
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import math
import os
import re
import struct
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Callable, Dict, List, Optional, Tuple

DEFAULT_REPO = "zai-org/GLM-5.3-Flash"
DEFAULT_ENDPOINT = "https://huggingface.co"
OUT_PREFIX = "model.language_model.layers.{L}."
SRC_PREFIXES = ("model.language_model.layers.{L}.", "model.layers.{L}.")
MARKER_TENSOR = "eh_proj.weight"
MAX_HEADER_BYTES = 256 * 1024 * 1024  # sanity bound on a safetensors JSON header

DTYPE_SIZE = {
    "F8_E4M3": 1,
    "BF16": 2,
    "F16": 2,
    "F32": 4,
    "I32": 4,
    "I16": 2,
    "U8": 1,
    "I8": 1,
}


class PlanError(Exception):
    """Usage / plan problem (exit 2)."""


class VerifyError(Exception):
    """Download / verify problem (exit 1)."""


class FetchError(VerifyError):
    def __init__(self, msg: str, retryable: bool = True):
        super().__init__(msg)
        self.retryable = retryable


# --------------------------------------------------------------------------------------------
# safetensors helpers
# --------------------------------------------------------------------------------------------


def tensor_nbytes(name: str, dtype: str, shape: List[int]) -> int:
    if dtype not in DTYPE_SIZE:
        raise VerifyError(f"tensor {name!r}: unsupported dtype {dtype!r}")
    if not isinstance(shape, list) or any((not isinstance(d, int)) or d < 0 for d in shape):
        raise VerifyError(f"tensor {name!r}: invalid shape {shape!r}")
    return math.prod(shape) * DTYPE_SIZE[dtype]


def parse_header(raw: bytes, where: str) -> dict:
    try:
        hdr = json.loads(raw.decode("utf-8"))
    except (ValueError, UnicodeDecodeError) as e:
        raise VerifyError(f"{where}: safetensors header is not valid JSON ({e})")
    if not isinstance(hdr, dict):
        raise VerifyError(f"{where}: safetensors header is not a JSON object")
    return hdr


def build_out_header(tensors: List[dict]) -> Tuple[bytes, int]:
    """Return (full prefix = 8-byte length + padded JSON header, data_size).

    Tensors are laid out contiguously in sorted-name order.
    """
    hdr: Dict[str, object] = {"__metadata__": {"format": "pt"}}
    off = 0
    for t in sorted(tensors, key=lambda x: x["name"]):
        hdr[t["name"]] = {
            "dtype": t["dtype"],
            "shape": t["shape"],
            "data_offsets": [off, off + t["nbytes"]],
        }
        t["out_off"] = off
        off += t["nbytes"]
    js = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    js += b" " * ((-len(js)) % 8)
    return struct.pack("<Q", len(js)) + js, off


# --------------------------------------------------------------------------------------------
# Sources
# --------------------------------------------------------------------------------------------


class _DropAuthOnRedirect(urllib.request.HTTPRedirectHandler):
    """Never forward the bearer token to a different host (CDN redirects)."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is not None:
            if urllib.parse.urlsplit(newurl).netloc != urllib.parse.urlsplit(req.full_url).netloc:
                for k in list(new.headers):
                    if k.lower() == "authorization":
                        del new.headers[k]
                for k in list(new.unredirected_hdrs):
                    if k.lower() == "authorization":
                        del new.unredirected_hdrs[k]
        return new


class RemoteSource:
    def __init__(self, endpoint: str, repo: str, revision: str, token: Optional[str],
                 retries: int, backoff: float, timeout: float):
        self.base = f"{endpoint.rstrip('/')}/{repo}/resolve/{urllib.parse.quote(revision, safe='')}"
        self.token = token
        self.retries = max(0, retries)
        self.backoff = max(0.0, backoff)
        self.timeout = timeout
        self.opener = urllib.request.build_opener(_DropAuthOnRedirect)
        self.fingerprint_id = f"remote:{repo}@{revision}"
        self.bytes_transferred = 0
        self.requests = 0

    def _url(self, name: str) -> str:
        return f"{self.base}/{urllib.parse.quote(name)}"

    def _headers(self, extra: Optional[dict] = None) -> dict:
        h = {"User-Agent": "xe-serve-extract-glm5-mtp-sidecar"}
        if self.token:
            h["Authorization"] = f"Bearer {self.token}"
        if extra:
            h.update(extra)
        return h

    def _retry(self, what: str, fn: Callable[[], bytes]) -> bytes:
        last: Optional[FetchError] = None
        for attempt in range(self.retries + 1):
            try:
                return fn()
            except FetchError as e:
                last = e
                if not e.retryable or attempt >= self.retries:
                    break
                delay = self.backoff * (2 ** attempt)
                print(f"retry {attempt + 1}/{self.retries} for {what}: {e}", file=sys.stderr)
                if delay > 0:
                    time.sleep(delay)
        assert last is not None
        raise FetchError(f"{what}: {last}", retryable=False)

    def get_file(self, name: str) -> bytes:
        """Fetch a small whole file (index / config)."""

        def once() -> bytes:
            req = urllib.request.Request(self._url(name), headers=self._headers())
            try:
                with self.opener.open(req, timeout=self.timeout) as r:
                    body = r.read()
                    cl = r.headers.get("Content-Length")
                    if cl is not None and int(cl) != len(body):
                        raise FetchError("truncated response", True)
            except urllib.error.HTTPError as e:
                raise FetchError(f"HTTP {e.code}", e.code >= 500 or e.code == 429)
            except (urllib.error.URLError, OSError, http.client.HTTPException) as e:
                raise FetchError(f"{type(e).__name__}: {e}", True)
            self.bytes_transferred += len(body)
            self.requests += 1
            return body

        return self._retry(f"GET {name}", once)

    def read_range(self, name: str, start: int, end: int) -> bytes:
        """Read bytes [start, end) of a remote file; fail closed on anything but exact 206."""
        want = end - start
        if want <= 0:
            return b""

        def once() -> bytes:
            req = urllib.request.Request(
                self._url(name), headers=self._headers({"Range": f"bytes={start}-{end - 1}"}))
            try:
                with self.opener.open(req, timeout=self.timeout) as r:
                    status = r.status
                    cr = r.headers.get("Content-Range")
                    if status != 206:
                        raise FetchError(
                            f"server answered HTTP {status} instead of 206 (Range ignored); "
                            "refusing to download whole shards", retryable=False)
                    m = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+|\*)", (cr or "").strip())
                    if not m or int(m.group(1)) != start or int(m.group(2)) != end - 1:
                        raise FetchError(f"unexpected Content-Range {cr!r} for bytes "
                                         f"{start}-{end - 1}", retryable=True)
                    body = r.read(want + 1)
            except urllib.error.HTTPError as e:
                raise FetchError(f"HTTP {e.code}", e.code >= 500 or e.code == 429)
            except FetchError:
                raise
            except (urllib.error.URLError, OSError, http.client.HTTPException) as e:
                raise FetchError(f"{type(e).__name__}: {e}", True)
            if len(body) != want:
                raise FetchError(f"expected {want} bytes, got {len(body)}", True)
            self.bytes_transferred += len(body)
            self.requests += 1
            return body

        return self._retry(f"range {name} bytes={start}-{end - 1}", once)

    # source-interface
    def read_shard_header(self, shard: str) -> Tuple[dict, int]:
        first = self.read_range(shard, 0, 8)
        n = struct.unpack("<Q", first)[0]
        if n <= 0 or n > MAX_HEADER_BYTES:
            raise VerifyError(f"{shard}: implausible safetensors header length {n}")
        return parse_header(self.read_range(shard, 8, 8 + n), shard), 8 + n


class LocalSource:
    def __init__(self, root: str):
        self.root = root
        self.fingerprint_id = "local"
        self.bytes_transferred = 0
        self.requests = 0

    def path(self, name: str) -> str:
        return os.path.join(self.root, name)

    def read_range(self, name: str, start: int, end: int) -> bytes:
        want = end - start
        try:
            with open(self.path(name), "rb") as f:
                f.seek(start)
                body = f.read(want)
        except OSError as e:
            raise VerifyError(f"cannot read {name}: {e}")
        if len(body) != want:
            raise VerifyError(f"{name}: short read at {start} (wanted {want}, got {len(body)}); "
                              "shard is truncated")
        self.requests += 1
        return body

    def read_shard_header(self, shard: str) -> Tuple[dict, int]:
        first = self.read_range(shard, 0, 8)
        n = struct.unpack("<Q", first)[0]
        if n <= 0 or n > MAX_HEADER_BYTES:
            raise VerifyError(f"{shard}: implausible safetensors header length {n}")
        return parse_header(self.read_range(shard, 8, 8 + n), shard), 8 + n


# --------------------------------------------------------------------------------------------
# Planning
# --------------------------------------------------------------------------------------------


def config_layers(cfg: dict) -> Optional[int]:
    for scope in (cfg, cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else {}):
        v = scope.get("num_hidden_layers")
        if isinstance(v, int) and v > 0:
            return v
    return None


def select_names(weight_map: Dict[str, str], layer: int) -> List[Tuple[str, str, str]]:
    """Return [(source_name, normalized_name, shard)] for the layer; fail on duplicates."""
    prefixes = [p.format(L=layer) for p in SRC_PREFIXES]
    out_prefix = OUT_PREFIX.format(L=layer)
    picked: List[Tuple[str, str, str]] = []
    seen: Dict[str, str] = {}
    for name, shard in weight_map.items():
        for p in prefixes:
            if name.startswith(p):
                norm = out_prefix + name[len(p):]
                if norm in seen:
                    raise PlanError(f"duplicate tensor after normalization: {norm!r} "
                                    f"(from {seen[norm]!r} and {name!r})")
                seen[norm] = name
                picked.append((name, norm, shard))
                break
    if not picked:
        raise PlanError(f"no tensors found for layer {layer} (prefixes {prefixes})")
    if (out_prefix + MARKER_TENSOR) not in seen:
        raise PlanError(f"layer {layer} has no {MARKER_TENSOR!r}: not a NextN (MTP) layer; "
                        "check --layer / --revision")
    return picked


def make_requests(shard_tensors: Dict[str, List[dict]], gap: int, chunk: int) -> List[dict]:
    """Coalesce tensor byte ranges per shard into request ranges [a, b)."""
    reqs: List[dict] = []
    for shard in sorted(shard_tensors):
        ts = sorted(shard_tensors[shard], key=lambda t: t["abs_start"])
        runs: List[List[int]] = []  # [start, end]
        for t in ts:
            s, e = t["abs_start"], t["abs_end"]
            if e - s == 0:
                continue
            if e - s > chunk:
                runs.append([s, e])  # oversize tensors are split below, never merged
                runs.append([-1, -1])  # barrier
                continue
            if (runs and runs[-1][0] >= 0 and s - runs[-1][1] <= gap
                    and e - runs[-1][0] <= chunk):
                runs[-1][1] = max(runs[-1][1], e)
            else:
                runs.append([s, e])
        for a, b in runs:
            if a < 0:
                continue
            pos = a
            while pos < b:
                nxt = min(b, pos + chunk)
                reqs.append({"shard": shard, "a": pos, "b": nxt})
                pos = nxt
    for r in reqs:
        r["key"] = f"{r['shard']}:{r['a']}-{r['b']}"
    return reqs


def build_plan(source, weight_map: Dict[str, str], layer: int, gap: int, chunk: int) -> dict:
    picked = select_names(weight_map, layer)
    by_shard: Dict[str, List[Tuple[str, str]]] = {}
    for src_name, norm, shard in picked:
        by_shard.setdefault(shard, []).append((src_name, norm))

    tensors: List[dict] = []
    shard_tensors: Dict[str, List[dict]] = {}
    for shard in sorted(by_shard):
        hdr, data_base = source.read_shard_header(shard)
        for src_name, norm in by_shard[shard]:
            ent = hdr.get(src_name)
            if not isinstance(ent, dict):
                raise VerifyError(f"{shard}: tensor {src_name!r} listed in the index is missing "
                                  "from the shard header")
            dtype, shape, offs = ent.get("dtype"), ent.get("shape"), ent.get("data_offsets")
            if (not isinstance(offs, list) or len(offs) != 2
                    or not all(isinstance(o, int) and o >= 0 for o in offs) or offs[1] < offs[0]):
                raise VerifyError(f"{shard}: tensor {src_name!r} has invalid data_offsets {offs!r}")
            nbytes = tensor_nbytes(src_name, dtype, shape)
            if offs[1] - offs[0] != nbytes:
                raise VerifyError(f"{shard}: tensor {src_name!r} spans {offs[1] - offs[0]} bytes "
                                  f"but dtype {dtype} x shape {shape} needs {nbytes}")
            t = {"name": norm, "src": src_name, "shard": shard, "dtype": dtype,
                 "shape": list(shape), "nbytes": nbytes,
                 "abs_start": data_base + offs[0], "abs_end": data_base + offs[1]}
            tensors.append(t)
            shard_tensors.setdefault(shard, []).append(t)

    names = [t["name"] for t in tensors]
    if len(set(names)) != len(names):  # defensive (select_names already checks)
        raise PlanError("duplicate tensor names after normalization")
    prefix_bytes, data_size = build_out_header(tensors)
    reqs = make_requests(shard_tensors, gap, chunk)
    total = len(prefix_bytes) + data_size

    h = hashlib.sha256()
    h.update(source.fingerprint_id.encode())
    h.update(prefix_bytes)
    for r in reqs:
        h.update(r["key"].encode())
    for t in sorted(tensors, key=lambda x: x["name"]):
        h.update(f"{t['src']}@{t['shard']}:{t['abs_start']}".encode())
    return {
        "layer": layer,
        "tensors": tensors,
        "shard_tensors": shard_tensors,
        "prefix": prefix_bytes,
        "data_size": data_size,
        "total": total,
        "requests": reqs,
        "request_bytes": sum(r["b"] - r["a"] for r in reqs),
        "fingerprint": h.hexdigest(),
    }


# --------------------------------------------------------------------------------------------
# Output
# --------------------------------------------------------------------------------------------


def atomic_write(path: str, data: bytes) -> None:
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def verify_output(path: str, plan: dict) -> None:
    """Re-verify the finished file: exact size and header bytes, per-tensor lengths."""
    if not os.path.isfile(path):
        raise VerifyError(f"{path} missing")
    size = os.path.getsize(path)
    if size != plan["total"]:
        raise VerifyError(f"{path}: size {size} != expected {plan['total']}")
    with open(path, "rb") as f:
        got = f.read(len(plan["prefix"]))
    if got != plan["prefix"]:
        raise VerifyError(f"{path}: header does not match the plan")
    n = struct.unpack("<Q", plan["prefix"][:8])[0]
    hdr = json.loads(plan["prefix"][8:8 + n].decode())
    end = 0
    for name, ent in hdr.items():
        if name == "__metadata__":
            continue
        a, b = ent["data_offsets"]
        if b - a != tensor_nbytes(name, ent["dtype"], ent["shape"]):
            raise VerifyError(f"{name}: byte length mismatch in output header")
        end = max(end, b)
    if 8 + n + end != size:
        raise VerifyError(f"{path}: total bytes written != header-declared size")


class Progress:
    def __init__(self, total: int):
        self.total = max(1, total)
        self.done = 0
        self.t0 = time.monotonic()
        self.last = 0.0

    def add(self, n: int, force: bool = False) -> None:
        self.done += n
        now = time.monotonic()
        if force or now - self.last >= 1.0:
            self.last = now
            dt = max(1e-6, now - self.t0)
            print(f"[extract] {100.0 * self.done / self.total:5.1f}%  "
                  f"{self.done / 1048576:.1f}/{self.total / 1048576:.1f} MiB  "
                  f"{self.done / 1048576 / dt:.1f} MiB/s", file=sys.stderr, flush=True)


def load_state(path: str, fingerprint: str) -> set:
    try:
        with open(path, "r", encoding="utf-8") as f:
            st = json.load(f)
        if st.get("version") == 1 and st.get("plan") == fingerprint:
            return set(st.get("done", []))
    except (OSError, ValueError, AttributeError):
        pass
    return set()


def save_state(path: str, fingerprint: str, done: set) -> None:
    atomic_write(path, json.dumps({"version": 1, "plan": fingerprint,
                                   "done": sorted(done)}).encode())


def extract(source, plan: dict, out_dir: str, config_bytes: bytes) -> Tuple[str, int, int]:
    """Write the sidecar. Returns (status, requests_done, requests_skipped)."""
    os.makedirs(out_dir, exist_ok=True)
    final = os.path.join(out_dir, "model.safetensors")
    part = final + ".part"
    state_path = part + ".state"
    cfg_path = os.path.join(out_dir, "config.json")

    if os.path.isfile(final):
        try:
            verify_output(final, plan)
            have = None
            if os.path.isfile(cfg_path):
                with open(cfg_path, "rb") as cf:
                    have = cf.read()
            if have != config_bytes:
                atomic_write(cfg_path, config_bytes)
            return "already-complete", 0, len(plan["requests"])
        except VerifyError as e:
            print(f"existing model.safetensors does not match the plan ({e}); rebuilding",
                  file=sys.stderr)

    reqs = plan["requests"]
    done = set()
    if os.path.isfile(part) and os.path.getsize(part) == plan["total"]:
        done = load_state(state_path, plan["fingerprint"]) & {r["key"] for r in reqs}
    if not done:
        # fresh start: (re)create the pre-sized part file
        with open(part, "wb") as f:
            f.truncate(plan["total"])
        save_state(state_path, plan["fingerprint"], set())
    skipped = len(done)

    pending = [r for r in reqs if r["key"] not in done]
    total_pending = sum(r["b"] - r["a"] for r in pending)
    progress = Progress(total_pending)
    n_done = 0
    with open(part, "r+b") as f:
        f.seek(0)
        f.write(plan["prefix"])
        data_base = len(plan["prefix"])
        for r in pending:
            body = source.read_range(r["shard"], r["a"], r["b"])
            if len(body) != r["b"] - r["a"]:
                raise VerifyError(f"short read for {r['key']}")
            for t in plan["shard_tensors"][r["shard"]]:
                lo, hi = max(r["a"], t["abs_start"]), min(r["b"], t["abs_end"])
                if lo >= hi:
                    continue
                f.seek(data_base + t["out_off"] + (lo - t["abs_start"]))
                f.write(body[lo - r["a"]:hi - r["a"]])
            f.flush()
            os.fsync(f.fileno())
            done.add(r["key"])
            save_state(state_path, plan["fingerprint"], done)
            n_done += 1
            progress.add(r["b"] - r["a"])
        f.flush()
        os.fsync(f.fileno())
    if pending:
        progress.add(0, force=True)

    if os.path.getsize(part) != plan["total"]:
        raise VerifyError("output size changed during extraction")
    verify_output(part, plan)
    os.replace(part, final)
    try:
        os.remove(state_path)
    except OSError:
        pass
    atomic_write(cfg_path, config_bytes)
    return "extracted", n_done, skipped


# --------------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------------


def load_local(root: str, out_dir: Optional[str]) -> Tuple[Dict[str, str], bytes]:
    if not os.path.isdir(root):
        raise PlanError(f"--local-dir {root!r} is not a directory")
    cfg_path = os.path.join(root, "config.json")
    if not os.path.isfile(cfg_path):
        raise PlanError("config.json not found in --local-dir")
    config_bytes = open(cfg_path, "rb").read()
    idx_path = os.path.join(root, "model.safetensors.index.json")
    weight_map: Dict[str, str] = {}
    if os.path.isfile(idx_path):
        try:
            wm = json.load(open(idx_path, "r", encoding="utf-8")).get("weight_map")
        except (OSError, ValueError, AttributeError):
            wm = None
        if not isinstance(wm, dict) or not wm:
            raise PlanError("model.safetensors.index.json has no usable weight_map")
        weight_map = dict(wm)
        for shard in sorted(set(weight_map.values())):
            if not os.path.isfile(os.path.join(root, shard)):
                raise PlanError(f"shard {shard!r} listed in the index is missing locally")
        return weight_map, config_bytes
    src = LocalSource(root)
    out_real = os.path.realpath(os.path.join(out_dir, "model.safetensors")) if out_dir else None
    shards = sorted(n for n in os.listdir(root) if n.endswith(".safetensors"))
    shards = [n for n in shards if os.path.realpath(os.path.join(root, n)) != out_real]
    if not shards:
        raise PlanError("no *.safetensors files and no index found in --local-dir")
    for shard in shards:
        hdr, _ = src.read_shard_header(shard)
        for name in hdr:
            if name == "__metadata__":
                continue
            if name in weight_map:
                raise PlanError(f"tensor {name!r} appears in more than one shard")
            weight_map[name] = shard
    return weight_map, config_bytes


def parse_args(argv: Optional[List[str]]) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        prog="extract_glm5_mtp_sidecar.py",
        description="Extract the GLM-5.3-Flash NextN (MTP) layer into a small --mtp-weights "
                    "sidecar directory using HTTP Range requests (or local shards).",
        epilog="Env: HF_ENDPOINT (default https://huggingface.co), HF_TOKEN (optional).")
    ap.add_argument("--repo", default=DEFAULT_REPO, help=f"HF repo (default {DEFAULT_REPO})")
    ap.add_argument("--revision", default="main", help="branch, tag or commit (default main)")
    ap.add_argument("--layer", type=int, default=None,
                    help="layer index to extract (default: num_hidden_layers from config.json)")
    ap.add_argument("--out", default=None, help="output directory (required unless --dry-run)")
    ap.add_argument("--local-dir", default=None,
                    help="read shards from this directory instead of the network")
    ap.add_argument("--dry-run", action="store_true",
                    help="print the plan and exit without writing anything")
    ap.add_argument("--chunk-mb", type=float, default=64.0,
                    help="maximum size of one range request in MiB (default 64)")
    ap.add_argument("--gap-kb", type=float, default=256.0,
                    help="merge ranges separated by at most this many KiB (default 256; the gap "
                         "bytes are downloaded and discarded)")
    ap.add_argument("--retries", type=int, default=5, help="retries per request (default 5)")
    ap.add_argument("--backoff", type=float, default=1.0,
                    help="initial retry backoff in seconds, doubled per attempt (default 1)")
    ap.add_argument("--timeout", type=float, default=60.0, help="socket timeout in seconds")
    args = ap.parse_args(argv)
    if not args.dry_run and not args.out:
        ap.error("--out is required unless --dry-run")
    if args.chunk_mb <= 0:
        ap.error("--chunk-mb must be > 0")
    if args.gap_kb < 0:
        ap.error("--gap-kb must be >= 0")
    if args.layer is not None and args.layer < 0:
        ap.error("--layer must be >= 0")
    return args


def run(args: argparse.Namespace) -> int:
    chunk = max(1, int(args.chunk_mb * 1048576))
    gap = int(args.gap_kb * 1024)

    if args.local_dir:
        weight_map, config_bytes = load_local(args.local_dir, args.out)
        source = LocalSource(args.local_dir)
    else:
        endpoint = os.environ.get("HF_ENDPOINT") or DEFAULT_ENDPOINT
        token = os.environ.get("HF_TOKEN") or None
        source = RemoteSource(endpoint, args.repo, args.revision, token,
                              args.retries, args.backoff, args.timeout)
        try:
            idx = json.loads(source.get_file("model.safetensors.index.json").decode("utf-8"))
            wm = idx.get("weight_map") if isinstance(idx, dict) else None
        except ValueError:
            wm = None
        if not isinstance(wm, dict) or not wm:
            raise PlanError("model.safetensors.index.json has no usable weight_map")
        weight_map = dict(wm)
        config_bytes = source.get_file("config.json")

    try:
        cfg = json.loads(config_bytes.decode("utf-8"))
    except ValueError:
        raise PlanError("config.json is not valid JSON")
    layer = args.layer if args.layer is not None else config_layers(cfg)
    if layer is None:
        raise PlanError("cannot determine the layer: no num_hidden_layers in config.json "
                        "(also checked text_config); pass --layer")

    plan = build_plan(source, weight_map, layer, gap, chunk)
    gib = plan["data_size"] / 1073741824
    shards = sorted(plan["shard_tensors"])
    print(f"plan: layer {layer}, {len(plan['tensors'])} tensors, {gib:.3f} GiB, "
          f"{len(shards)} shard(s) ({', '.join(shards)}), {len(plan['requests'])} range "
          f"request(s), {plan['request_bytes'] / 1073741824:.3f} GiB to transfer")
    if args.dry_run:
        return 0

    status, n_done, n_skipped = extract(source, plan, args.out, config_bytes)
    follow = f"xe-serve --model <main_model_dir> --mtp-weights {args.out} --mtp-k 3 ..."
    if status == "already-complete":
        print(f"{args.out}/model.safetensors already complete and verified "
              f"({len(plan['tensors'])} tensors, {plan['total']} bytes); nothing to do")
    else:
        print(f"wrote {args.out}/model.safetensors ({len(plan['tensors'])} tensors, "
              f"{plan['total']} bytes) + config.json; {n_done} request(s) done, "
              f"{n_skipped} resumed/skipped; transferred {source.bytes_transferred} bytes")
    print(f"next: {follow}")
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    try:
        return run(args)
    except PlanError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    except VerifyError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("interrupted; re-run the same command to resume", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
