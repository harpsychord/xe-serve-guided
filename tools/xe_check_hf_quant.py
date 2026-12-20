#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors

"""Inspect an EXL3/Xe quantization checkpoint before downloading model shards.

Works on a local checkpoint directory or a Hugging Face repository id. Remote inspection uses small JSON files,
safetensors indexes, and safetensors headers only; it never downloads model weight shards.

    python3 tools/xe_check_hf_quant.py <hf_repo_id_or_local_dir> [--vram-gb N] [--gpus N] [--ram-gb N] [--disk-gb N] [--json]
"""
import argparse
import gzip
import io
import json
import os
import re
import struct
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

GIB = 1024.0 ** 3
USER_AGENT = "xe-serve-quant-check/1.0"
ALLOWED_EXPERT_BPW = {2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0}
DEEPSEEK_ENGRAM_GIB = 189.0


def gib(nbytes):
    return float(nbytes or 0) / GIB


def fmt_gib(value):
    return f"{value:.2f} GiB"


def load_json_bytes(data, label):
    try:
        return json.loads(data.decode("utf-8"))
    except Exception as exc:
        raise RuntimeError(f"Fail-closed: could not parse {label} as JSON: {exc}") from exc


def fetch_url(url, timeout=45, range_spec=None, gzip_ok=True):
    headers = {"User-Agent": USER_AGENT}
    if range_spec:
        headers["Range"] = range_spec
        headers["Accept-Encoding"] = "identity"
    elif gzip_ok:
        headers["Accept-Encoding"] = "gzip"
    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = resp.read()
            if resp.headers.get("Content-Encoding", "").lower() == "gzip":
                data = gzip.decompress(data)
            return data
    except urllib.error.HTTPError:
        raise
    except Exception as exc:
        raise RuntimeError(f"network inspection failed for {url}: {exc}") from exc


def hf_file_url(repo, filename, revision="main"):
    quoted_repo = urllib.parse.quote(repo, safe="/")
    quoted_name = urllib.parse.quote(filename, safe="/")
    quoted_rev = urllib.parse.quote(revision, safe="")
    return f"https://huggingface.co/{quoted_repo}/resolve/{quoted_rev}/{quoted_name}"


def fetch_hf_api(repo, revision="main"):
    quoted_repo = urllib.parse.quote(repo, safe="/")
    if revision == "main":
        url = f"https://huggingface.co/api/models/{quoted_repo}"
    else:
        quoted_rev = urllib.parse.quote(revision, safe="")
        url = f"https://huggingface.co/api/models/{quoted_repo}/revision/{quoted_rev}"
    try:
        return load_json_bytes(fetch_url(url, timeout=30), "Hugging Face repo metadata")
    except Exception:
        return {}


def fetch_remote_file(repo, filename, revision="main", required=True):
    url = hf_file_url(repo, filename, revision)
    try:
        return fetch_url(url, timeout=90)
    except urllib.error.HTTPError as exc:
        if exc.code == 404 and not required:
            return None
        if exc.code == 404:
            raise RuntimeError(f"Fail-closed: required file {filename!r} not found in {repo}") from exc
        raise RuntimeError(f"network inspection failed for {repo}/{filename}: HTTP {exc.code}") from exc


def fetch_remote_range(repo, filename, start, end, revision="main"):
    url = hf_file_url(repo, filename, revision)
    return fetch_url(url, timeout=45, range_spec=f"bytes={start}-{end}", gzip_ok=False)


def parse_safetensors_header_prefix(data, label, total_size=None):
    if len(data) < 8:
        raise RuntimeError(f"Fail-closed: {label} is too short to be a safetensors file")
    header_len = struct.unpack("<Q", data[:8])[0]
    if header_len <= 0 or header_len > 256 * 1024 * 1024:
        raise RuntimeError(f"Fail-closed: {label} has invalid safetensors header length {header_len}")
    if len(data) < 8 + header_len:
        raise RuntimeError(f"Fail-closed: short read while parsing {label} safetensors header")
    try:
        header = json.loads(data[8:8 + header_len].decode("utf-8"))
    except Exception as exc:
        raise RuntimeError(f"Fail-closed: malformed safetensors header in {label}: {exc}") from exc
    payload_end = 0
    tensor_names = []
    dtypes = {}
    for name, rec in header.items():
        if name == "__metadata__":
            continue
        if not isinstance(rec, dict):
            continue
        tensor_names.append(name)
        dtypes[rec.get("dtype", "?")] = dtypes.get(rec.get("dtype", "?"), 0) + 1
        offs = rec.get("data_offsets")
        if isinstance(offs, list) and len(offs) == 2:
            payload_end = max(payload_end, int(offs[1]))
    return {
        "label": label,
        "metadata": header.get("__metadata__", {}) if isinstance(header.get("__metadata__"), dict) else {},
        "tensor_count": len(tensor_names),
        "tensor_names": tensor_names,
        "dtypes": dtypes,
        "header_bytes": int(header_len),
        "payload_bytes": int(payload_end),
        "total_bytes": int(total_size if total_size is not None else 8 + header_len + payload_end),
    }


def read_local_safetensors_header(path):
    with open(path, "rb") as f:
        first = f.read(8)
        if len(first) < 8:
            raise RuntimeError(f"Fail-closed: {path} is too short to be a safetensors file")
        header_len = struct.unpack("<Q", first)[0]
        if header_len > 256 * 1024 * 1024:
            raise RuntimeError(f"Fail-closed: {path} has invalid safetensors header length {header_len}")
        rest = f.read(header_len)
    return parse_safetensors_header_prefix(first + rest, str(path), total_size=os.path.getsize(path))


def read_remote_safetensors_header(repo, filename, revision="main", probe_bytes=256 * 1024):
    probe = fetch_remote_range(repo, filename, 0, probe_bytes - 1, revision)
    return parse_safetensors_header_prefix(probe, filename)


def is_vision_module(name):
    n = name.lower()
    return (
        n.startswith(("vision.", "visual.", "model.visual", "model.vision", "aligner."))
        or ".vision." in n
        or ".visual." in n
    )


def is_mtp_module(name):
    parts = name.lower().split(".")
    return "mtp" in parts or any(p.startswith("mtp") and p != "mtp" for p in parts[:2])


def tensor_category(module_name):
    n = module_name.lower()
    if "ngram" in n:
        return "ngram"
    if is_vision_module(n):
        return "vision_aligner"
    if is_mtp_module(n):
        return "mtp"
    if "embed" in n and "engram" not in n:
        return "embedding_host"
    return "decoder_runtime"


def stream_remote_lines(repo, filename, revision="main"):
    """Yield lines from a remote text file without materializing it in memory.

    Hugging Face quantization metadata can be tens of MB uncompressed. It is metadata rather than model
    weights, but the checker still streams it because contributors often run on the same small-RAM machines
    xe-serve targets.
    """
    url = hf_file_url(repo, filename, revision)
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept-Encoding": "gzip"})
    try:
        resp = urllib.request.urlopen(req, timeout=90)
    except urllib.error.HTTPError:
        raise
    except Exception as exc:
        raise RuntimeError(f"network inspection failed for {repo}/{filename}: {exc}") from exc
    with resp:
        raw = resp
        if resp.headers.get("Content-Encoding", "").lower() == "gzip":
            raw = gzip.GzipFile(fileobj=resp)
        text = io.TextIOWrapper(raw, encoding="utf-8", errors="strict")
        for line in text:
            yield line


def analyze_quant_config_stream(lines):
    """Parse the EXL3 quantization metadata emitted in pretty-printed tensor_storage form.

    The scanner keeps only running counters. It recognizes the schema used by EXL3 v3 checkpoints; if a
    future minified/incompatible schema is encountered it returns only the scalar fields rather than
    guessing byte categories.
    """
    scalars = {}
    calibration = {}
    cat_bytes = {"decoder_runtime": 0, "embedding_host": 0, "vision_aligner": 0, "mtp": 0, "ngram": 0}
    expert_hist = {}
    all_hist = {}
    quantized_modules = 0
    in_storage = False
    current_module = None

    scalar_keys = ("quant_method", "version", "bits", "head_bits", "codebook", "mtp_bits")
    for line in lines:
        if not in_storage:
            for key in scalar_keys:
                if key not in scalars:
                    m = re.search(rf'"{key}"\s*:\s*("(?:[^"\\]|\\.)*"|[-0-9.]+|true|false|null)', line)
                    if m:
                        token = m.group(1)
                        try:
                            scalars[key] = json.loads(token)
                        except Exception:
                            scalars[key] = token.strip('"')
            if '"calibration"' in line or (calibration is not None and not in_storage):
                mrow = re.search(r'"rows"\s*:\s*([0-9]+)', line)
                mcol = re.search(r'"cols"\s*:\s*([0-9]+)', line)
                if mrow:
                    calibration["rows"] = int(mrow.group(1))
                if mcol:
                    calibration["cols"] = int(mcol.group(1))
            if re.match(r'^\s*"tensor_storage"\s*:\s*\{', line):
                in_storage = True
            continue

        mm = re.match(r'^        "((?:[^"\\]|\\.)*)"\s*:\s*\{\s*$', line)
        if mm:
            try:
                current_module = json.loads('"' + mm.group(1) + '"')
            except Exception:
                current_module = mm.group(1)
            continue
        if current_module is None:
            continue
        mb = re.search(r'"bits_per_weight"\s*:\s*([-0-9.]+)', line)
        if mb:
            try:
                bpwf = float(mb.group(1))
            except Exception:
                continue
            quantized_modules += 1
            key = f"{bpwf:g}"
            all_hist[key] = all_hist.get(key, 0) + 1
            if ".experts." in current_module or ".ffn.experts." in current_module:
                expert_hist[key] = expert_hist.get(key, 0) + 1
            continue
        mn = re.search(r'"n_bytes"\s*:\s*([0-9]+)', line)
        if mn:
            cat_bytes[tensor_category(current_module)] += int(mn.group(1))

    unsupported = sorted(float(x) for x in expert_hist if float(x) not in ALLOWED_EXPERT_BPW)
    return {
        "present": True,
        "quant_method": scalars.get("quant_method"),
        "version": scalars.get("version"),
        "bits": scalars.get("bits"),
        "head_bits": scalars.get("head_bits"),
        "codebook": scalars.get("codebook"),
        "mtp_bits": scalars.get("mtp_bits"),
        "calibration": calibration,
        "expert_bitrates": dict(sorted(expert_hist.items(), key=lambda kv: float(kv[0]))),
        "all_bitrates": dict(sorted(all_hist.items(), key=lambda kv: float(kv[0]))),
        "unsupported_expert_bitrates": unsupported,
        "tensor_bytes_by_category": cat_bytes,
        "quantized_module_count": quantized_modules,
        "streamed": True,
    }


def analyze_quant_config(qcfg):
    out = {
        "present": bool(qcfg),
        "quant_method": None,
        "version": None,
        "bits": None,
        "head_bits": None,
        "codebook": None,
        "mtp_bits": None,
        "calibration": {},
        "expert_bitrates": {},
        "all_bitrates": {},
        "unsupported_expert_bitrates": [],
        "tensor_bytes_by_category": {},
        "quantized_module_count": 0,
    }
    if not isinstance(qcfg, dict):
        return out
    out["quant_method"] = qcfg.get("quant_method")
    out["version"] = qcfg.get("version")
    out["bits"] = qcfg.get("bits")
    out["head_bits"] = qcfg.get("head_bits")
    out["codebook"] = qcfg.get("codebook")
    out["mtp_bits"] = qcfg.get("mtp_bits")
    if isinstance(qcfg.get("calibration"), dict):
        out["calibration"] = dict(qcfg["calibration"])

    storage = qcfg.get("tensor_storage")
    if not isinstance(storage, dict):
        return out

    expert_hist = {}
    all_hist = {}
    cat_bytes = {"decoder_runtime": 0, "embedding_host": 0, "vision_aligner": 0, "mtp": 0, "ngram": 0}
    quantized_modules = 0
    for module, rec in storage.items():
        if not isinstance(rec, dict):
            continue
        cat = tensor_category(str(module))
        stored = rec.get("stored_tensors")
        if isinstance(stored, dict):
            for _tname, trec in stored.items():
                if isinstance(trec, dict):
                    try:
                        cat_bytes[cat] += int(trec.get("n_bytes") or 0)
                    except Exception:
                        pass
        bpw = rec.get("bits_per_weight")
        if bpw is not None:
            try:
                bpwf = float(bpw)
            except Exception:
                continue
            quantized_modules += 1
            key = f"{bpwf:g}"
            all_hist[key] = all_hist.get(key, 0) + 1
            if ".experts." in str(module) or ".ffn.experts." in str(module):
                expert_hist[key] = expert_hist.get(key, 0) + 1
    out["expert_bitrates"] = dict(sorted(expert_hist.items(), key=lambda kv: float(kv[0])))
    out["all_bitrates"] = dict(sorted(all_hist.items(), key=lambda kv: float(kv[0])))
    out["unsupported_expert_bitrates"] = sorted(
        float(x) for x in expert_hist if float(x) not in ALLOWED_EXPERT_BPW
    )
    out["tensor_bytes_by_category"] = cat_bytes
    out["quantized_module_count"] = quantized_modules
    return out


def analyze_weight_map(weight_map):
    keys = list(weight_map or {})
    lower = [k.lower() for k in keys]
    return {
        "tensor_entries": len(keys),
        "mul1_entries": sum(1 for k in lower if k.endswith(".mul1")),
        "mcg_entries": sum(1 for k in lower if k.endswith(".mcg") or ".mcg." in k),
        "trellis_entries": sum(1 for k in lower if k.endswith(".trellis")),
        "has_mtp": any(re.search(r"(?:^|[.])mtp(?:[0-9]+)?[.]", k) for k in lower),
        "has_dspark_confidence": any("confidence_head" in k for k in lower),
        "has_vision": any(is_vision_module(k) for k in lower),
        "has_embedded_ngram_tensors": any("ngram_embedding" in k for k in lower),
        "has_embedded_engram_embeddings": any("engram.embed" in k for k in lower),
        "shard_count": len(set(weight_map.values())) if weight_map else 0,
    }


def detect_family(config, label):
    text_cfg = config.get("text_config") if isinstance(config.get("text_config"), dict) else {}
    model_type = str(config.get("model_type") or text_cfg.get("model_type") or "").lower()
    archs = config.get("architectures") or text_cfg.get("architectures") or []
    arch = " ".join(str(x) for x in archs).lower()
    lab = label.lower()
    if "deepseek_v41" in model_type or "deepseekv41" in arch or "deepseek-v4.1" in lab:
        generation = "1214" if "1214" in lab else ("1017" if "1017" in lab else "unknown")
        return {"key": "deepseek_v41", "name": f"DeepSeek-V4.1-Flash ({generation})", "generation": generation}
    if "qwen4" in model_type or "qwen4" in arch or "qwen4" in lab:
        if "moe" in model_type or "moe" in arch or "35b-a3b" in lab or config.get("num_experts") or config.get("n_routed_experts"):
            return {"key": "qwen4_moe", "name": "Qwen4-35B-A3B / Qwen4 MoE", "generation": "unknown"}
        return {"key": "qwen4_dense", "name": "Qwen4 dense/hybrid", "generation": "unknown"}
    if "gemma" in model_type or "gemma" in arch or "gemma" in lab:
        return {"key": "gemma4", "name": "Gemma-4", "generation": "unknown"}
    if "lfm" in model_type or "lfm" in arch or "lfm" in lab:
        return {"key": "lfm", "name": "LiquidAI LFM", "generation": "unknown"}
    if "gpt" in model_type or "gpt" in arch or "gpt-oss" in lab:
        return {"key": "gpt_oss", "name": "GPT-OSS", "generation": "unknown"}
    return {"key": model_type or arch or "unknown", "name": model_type or arch or "unknown", "generation": "unknown"}


def engram_download_command(generation):
    if generation == "1214":
        return (
            "hf download deepseek-ai/DeepSeek-V4.1-Flash-1214 \\\n"
            "  --include \"model-00047-of-00048.safetensors\" \"model-00048-of-00048.safetensors\" \"config.json\" \"inference/*\" \\\n"
            "  --local-dir ~/models/dsv41-1214-engram"
        )
    if generation == "1017":
        return (
            "hf download deepseek-ai/DeepSeek-V4.1-Flash-1017 \\\n"
            "  --include \"model-00047-of-00048.safetensors\" \"model-00048-of-00048.safetensors\" \\\n"
            "  --local-dir ~/models/dsv41-1017-engram"
        )
    return "Download the two matching model-00047/00048 Engram shards from the same DeepSeek-V4.1 release as the model."


def inspect_local(target):
    root = Path(target).expanduser()
    if not root.is_dir():
        raise RuntimeError(f"Fail-closed: {target} is not a local directory")
    cfg_path = root / "config.json"
    if not cfg_path.exists():
        raise RuntimeError(f"Fail-closed: missing config.json in {root}")
    config = json.loads(cfg_path.read_text())
    qcfg = None
    qpath = root / "quantization_config.json"
    if qpath.exists():
        qcfg = json.loads(qpath.read_text())
    elif isinstance(config.get("quantization_config"), dict):
        qcfg = config["quantization_config"]

    index_path = root / "model.safetensors.index.json"
    if not index_path.exists():
        matches = sorted(root.glob("*.safetensors.index.json"))
        index_path = matches[0] if matches else None
    weight_map = {}
    total_size = 0
    if index_path:
        idx = json.loads(index_path.read_text())
        weight_map = idx.get("weight_map", {}) if isinstance(idx.get("weight_map"), dict) else {}
        total_size = int((idx.get("metadata") or {}).get("total_size") or 0)
    else:
        for st in sorted(root.glob("*.safetensors")):
            if st.name == "ngram_embedding.safetensors":
                continue
            hdr = read_local_safetensors_header(st)
            for name in hdr["tensor_names"]:
                weight_map[name] = st.name
            total_size += st.stat().st_size

    ngram = None
    npath = root / "ngram_embedding.safetensors"
    if npath.exists():
        ngram = read_local_safetensors_header(npath)
    return {
        "input": str(root),
        "input_kind": "local",
        "config": config,
        "quant": analyze_quant_config(qcfg),
        "weight_map": weight_map,
        "weight_stats": analyze_weight_map(weight_map),
        "model_total_bytes": total_size,
        "ngram_header": ngram,
        "remote_files": [],
    }


def inspect_remote(repo, revision="main"):
    api = fetch_hf_api(repo, revision)
    files = [s.get("rfilename") for s in api.get("siblings", []) if isinstance(s, dict) and s.get("rfilename")]
    config_data = fetch_remote_file(repo, "config.json", revision, required=True)
    config = load_json_bytes(config_data, "config.json")
    quant_analysis = None
    try:
        quant_analysis = analyze_quant_config_stream(stream_remote_lines(repo, "quantization_config.json", revision))
    except urllib.error.HTTPError as exc:
        if exc.code != 404:
            raise RuntimeError(f"network inspection failed for {repo}/quantization_config.json: HTTP {exc.code}") from exc
    if quant_analysis is None and isinstance(config.get("quantization_config"), dict):
        quant_analysis = analyze_quant_config(config["quantization_config"])
    if quant_analysis is None:
        quant_analysis = analyze_quant_config(None)

    idata = fetch_remote_file(repo, "model.safetensors.index.json", revision, required=False)
    weight_map = {}
    total_size = 0
    if idata:
        idx = load_json_bytes(idata, "model.safetensors.index.json")
        weight_map = idx.get("weight_map", {}) if isinstance(idx.get("weight_map"), dict) else {}
        total_size = int((idx.get("metadata") or {}).get("total_size") or 0)
    elif "model.safetensors" in files:
        hdr = read_remote_safetensors_header(repo, "model.safetensors", revision)
        weight_map = {name: "model.safetensors" for name in hdr["tensor_names"]}
        total_size = int(hdr["total_bytes"])

    ngram = None
    if "ngram_embedding.safetensors" in files or not files:
        try:
            ngram = read_remote_safetensors_header(repo, "ngram_embedding.safetensors", revision)
        except urllib.error.HTTPError as exc:
            if exc.code != 404:
                raise
        except RuntimeError:
            ngram = None
    return {
        "input": repo,
        "input_kind": "huggingface",
        "revision": revision,
        "config": config,
        "quant": quant_analysis,
        "weight_map": weight_map,
        "weight_stats": analyze_weight_map(weight_map),
        "model_total_bytes": total_size,
        "ngram_header": ngram,
        "remote_files": files,
    }


def compatibility_report(report):
    q = report["quant"]
    ws = report["weight_stats"]
    family = report["family"]
    errors = []
    warnings = []
    notes = []
    method = q.get("quant_method")
    if method == "exl3":
        if q.get("codebook") == "mul1":
            notes.append("EXL3 codebook mul1: compatible with the zero-conversion xe-serve loader")
        elif q.get("codebook"):
            errors.append(f"EXL3 codebook {q.get('codebook')!r} is not mul1; xe-serve rejects it fail-closed")
        else:
            warnings.append("EXL3 codebook is not declared; inspect .mul1 scalars before serving")
        if q.get("unsupported_expert_bitrates"):
            vals = ", ".join(f"{x:g}" for x in q["unsupported_expert_bitrates"])
            errors.append(f"expert bitrate(s) outside the xe-serve kernel set 2.0..6.0 bpw: {vals}")
        if ws["mcg_entries"]:
            errors.append(f"found {ws['mcg_entries']} .mcg tensor entries; xe-serve is mul1-first")
        if not ws["mul1_entries"]:
            warnings.append("no .mul1 scalar entries found in the safetensors index")
    elif method:
        warnings.append(f"quant_method {method!r} is not EXL3; this report is informational, not an EXL3 compatibility proof")
    else:
        warnings.append("no quantization_config.json found; format cannot be verified by this tool")

    if q.get("mtp_bits") is not None:
        notes.append(f"mtp_bits declared: {q['mtp_bits']} bpw")
    if family["key"] == "deepseek_v41":
        if ws["has_mtp"]:
            bpp = f" at {q.get('mtp_bits')} bpw" if q.get("mtp_bits") is not None else ""
            notes.append(f"DSpark mtp.* tensors bundled{bpp}; --dspark is usable after full validation")
        else:
            notes.append("DSpark mtp.* tensors absent; launch without --dspark")
    elif ws["has_mtp"]:
        notes.append("MTP tensors present in the safetensors index")

    return {"errors": errors, "warnings": warnings, "notes": notes, "compatible": not errors}


def evaluate_hardware(report, vram_gb, gpus, ram_gb, disk_gb):
    if vram_gb is None and ram_gb is None and disk_gb is None:
        return None
    gpus = int(gpus or 1)
    total_vram = float(vram_gb or 0) * gpus
    qcat = report["quant"].get("tensor_bytes_by_category") or {}
    decoder_gib = gib(qcat.get("decoder_runtime", 0))
    total_model_gib = gib(report["model_total_bytes"])
    ngram_gib = gib((report.get("ngram_header") or {}).get("total_bytes", 0))
    external_engram_gib = DEEPSEEK_ENGRAM_GIB if report.get("external_engram_required") else 0.0
    disk_need = total_model_gib + ngram_gib + external_engram_gib
    lines = []
    verdict = "unknown"
    launch = None

    if disk_gb is not None:
        if float(disk_gb) >= disk_need:
            lines.append(f"disk: fits ({float(disk_gb):.1f} GiB supplied >= {disk_need:.1f} GiB required)")
        else:
            lines.append(f"disk: NOT enough ({float(disk_gb):.1f} GiB supplied < {disk_need:.1f} GiB required)")
            verdict = "no-disk"

    fam = report["family"]["key"]
    if fam == "deepseek_v41":
        host = max(4, int(float(ram_gb or 0) - 24)) if ram_gb is not None else None
        if vram_gb is None or ram_gb is None:
            verdict = "incomplete-hardware-input"
            lines.append("DeepSeek verdict needs both --vram-gb/--gpus and --ram-gb")
        elif total_vram < 30:
            verdict = "not-fit"
            lines.append(f"VRAM: NOT fit ({total_vram:.1f} GiB total below the practical 32 GiB minimum)")
        elif float(ram_gb) < 64:
            verdict = "not-fit"
            lines.append(f"RAM: NOT recommended ({float(ram_gb):.1f} GiB below the practical 64 GiB minimum)")
        elif verdict != "no-disk":
            if gpus >= 4 and float(ram_gb) >= 128:
                verdict = "high-residency-fit"
            elif gpus >= 2:
                verdict = "reference-fit"
            else:
                verdict = "fit-nvme-heavy"
            lines.append(
                f"VRAM/RAM: {verdict} ({total_vram:.1f} GiB total VRAM, {float(ram_gb):.1f} GiB RAM, host cache budget {host} GiB)"
            )
        if host is not None:
            pp = "--pp auto --devices all " if gpus > 1 else ""
            seq = "131072" if gpus > 1 else "65536"
            launch = (
                f"xe-serve serve --model <model-dir> --engram-dir <engram-dir> {pp}"
                f"--moe-host-gb {host} --max-seq {seq} --dspark 5 --compact-threshold 0.85"
            )
    else:
        mtp_gib = gib(qcat.get("mtp", 0)) if report["weight_stats"].get("has_mtp") else 0.0
        estimated = (decoder_gib + mtp_gib) or total_model_gib
        reserve = 1.75 * gpus
        need = estimated + reserve
        if vram_gb is None:
            verdict = "incomplete-hardware-input"
            lines.append("pass --vram-gb for a VRAM fit verdict")
        elif total_vram >= need:
            verdict = "resident-fit-estimate" if verdict == "unknown" else verdict
            lines.append(
                f"VRAM: resident fit estimate ({fmt_gib(estimated)} runtime decoder weights + {reserve:.2f} GiB reserve <= {total_vram:.1f} GiB total)"
            )
        elif ram_gb is not None:
            host_available = max(0.0, float(ram_gb) - 8.0)
            if total_vram + host_available >= need:
                verdict = "host-offload-fit-estimate" if verdict == "unknown" else verdict
                lines.append(
                    f"VRAM/RAM: tiered MoE/offload fit estimate (needs {need:.2f} GiB; VRAM+pinned-host budget {total_vram + host_available:.2f} GiB)"
                )
            else:
                verdict = "not-fit-estimate"
                lines.append(f"VRAM/RAM: NOT fit estimate (needs {need:.2f} GiB before KV/context)")
        else:
            verdict = "not-fit-estimate"
            lines.append(f"VRAM: below resident estimate ({total_vram:.1f} GiB total < {need:.2f} GiB before KV/context)")
        lines.append("estimate is weights/runtime-reserve only; context KV, concurrency, vision, and drafters add memory")

    return {
        "verdict": verdict,
        "gpus": gpus,
        "vram_gb_per_gpu": vram_gb,
        "total_vram_gb": total_vram if vram_gb is not None else None,
        "ram_gb": ram_gb,
        "disk_gb": disk_gb,
        "disk_required_gib": disk_need,
        "decoder_runtime_weight_gib": decoder_gib,
        "lines": lines,
        "launch_suggestion": launch,
    }


def finalize_report(base, hardware_args):
    family = detect_family(base["config"], base["input"])
    base["family"] = family
    ws = base["weight_stats"]
    ngram = base.get("ngram_header")
    ngram_meta = (ngram or {}).get("metadata", {})
    base["ngram_status"] = {
        "present": bool(ngram),
        "format": ngram_meta.get("format"),
        "codebook": ngram_meta.get("codebook"),
        "rows": ngram_meta.get("rows"),
        "row_dim": ngram_meta.get("row_dim"),
        "total_bytes": (ngram or {}).get("total_bytes", 0),
    }
    base["external_engram_required"] = bool(
        family["key"] == "deepseek_v41" and not ws.get("has_embedded_engram_embeddings")
    )
    base["engram_download_command"] = engram_download_command(family.get("generation")) if family["key"] == "deepseek_v41" else None
    base["compatibility"] = compatibility_report(base)
    base["hardware"] = evaluate_hardware(base, *hardware_args)
    slim = dict(base)
    slim.pop("weight_map", None)
    slim.pop("remote_files", None)
    slim.pop("config", None)
    return slim


def inspect_target(target, revision="main", hardware_args=(None, 1, None, None)):
    path = Path(target).expanduser()
    if path.exists():
        base = inspect_local(str(path))
    else:
        if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", target):
            raise RuntimeError(
                f"Fail-closed: {target!r} is neither an existing local directory nor a Hugging Face repo id of the form namespace/name"
            )
        base = inspect_remote(target, revision)
    return finalize_report(base, hardware_args)


def print_human(report):
    q = report["quant"]
    ws = report["weight_stats"]
    comp = report["compatibility"]
    print(f"xe-serve quant compatibility report: {report['input']}")
    print(f"  input: {report['input_kind']}" + (f" @ {report.get('revision')}" if report.get("revision") else ""))
    print(f"  model family: {report['family']['name']}")
    print(f"  weight index: {fmt_gib(gib(report['model_total_bytes']))} across {ws['shard_count']} shard(s), {ws['tensor_entries']} tensor entries")
    if q["present"]:
        cal = q.get("calibration") or {}
        cal_s = ""
        if cal.get("rows") and cal.get("cols"):
            cal_s = f", calibration {cal.get('rows')}x{cal.get('cols')}"
        print(
            "  quantization: "
            f"{q.get('quant_method')} bits={q.get('bits')} head_bits={q.get('head_bits')} "
            f"codebook={q.get('codebook')} mtp_bits={q.get('mtp_bits')}{cal_s}"
        )
        if q.get("expert_bitrates"):
            hist = ", ".join(f"{k}bpw x{v}" for k, v in q["expert_bitrates"].items())
            print(f"  expert bitrates: {hist}")
        else:
            print("  expert bitrates: none declared/found")
    else:
        print("  quantization: no quantization_config found")
    print(f"  EXL3 tensor markers: .mul1={ws['mul1_entries']}, .trellis={ws['trellis_entries']}, .mcg={ws['mcg_entries']}")
    print(f"  bundled sidecars: mtp={'yes' if ws['has_mtp'] else 'no'}, vision={'yes' if ws['has_vision'] else 'no'}")
    ns = report["ngram_status"]
    if ns["present"]:
        print(
            f"  PLE/ngram sidecar: {ns.get('format') or 'present'} rows={ns.get('rows')} row_dim={ns.get('row_dim')} "
            f"size={fmt_gib(gib(ns['total_bytes']))}"
        )
    else:
        print("  PLE/ngram sidecar: absent")
    if report["external_engram_required"]:
        print(f"  external Engram: REQUIRED (~{DEEPSEEK_ENGRAM_GIB:.0f} GiB, matching {report['family']['generation']} release)")
        print("  Engram download:")
        for line in report["engram_download_command"].splitlines():
            print(f"    {line}")
    elif report["family"]["key"] == "deepseek_v41":
        print("  external Engram: embedded embeddings detected; still validate schema before serving")

    print("  compatibility:")
    for note in comp["notes"]:
        print(f"    [ok] {note}")
    for warn in comp["warnings"]:
        print(f"    [warn] {warn}")
    for err in comp["errors"]:
        print(f"    [fail] {err}")
    print(f"  verdict: {'COMPATIBLE' if comp['compatible'] else 'NOT COMPATIBLE'} (static inspection)")

    hw = report.get("hardware")
    if hw:
        print("  hardware fit:")
        for line in hw["lines"]:
            print(f"    {line}")
        print(f"    disk required estimate: {hw['disk_required_gib']:.1f} GiB")
        if hw.get("decoder_runtime_weight_gib"):
            print(f"    decoder runtime weight estimate: {hw['decoder_runtime_weight_gib']:.2f} GiB")
        print(f"    verdict: {hw['verdict']}")
        if hw.get("launch_suggestion"):
            print("    launch suggestion:")
            print(f"      {hw['launch_suggestion']}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("target", help="Hugging Face repo id (namespace/name) or local checkpoint directory")
    ap.add_argument("--revision", default="main", help="Hugging Face revision (default: main)")
    ap.add_argument("--vram-gb", type=float, help="VRAM per GPU in GB/GiB-class units")
    ap.add_argument("--gpus", type=int, default=1, help="number of GPUs (default: 1)")
    ap.add_argument("--ram-gb", type=float, help="host RAM in GB/GiB-class units")
    ap.add_argument("--disk-gb", type=float, help="free disk in GB/GiB-class units")
    ap.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    args = ap.parse_args(argv)
    try:
        report = inspect_target(
            args.target,
            revision=args.revision,
            hardware_args=(args.vram_gb, args.gpus, args.ram_gb, args.disk_gb),
        )
    except Exception as exc:
        if args.json:
            print(json.dumps({"error": str(exc)}, indent=2))
        else:
            print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print_human(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
